#include "simulation/scenario/xosc_parser.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <set>
#include <sstream>

namespace gs {

namespace {

// ---------------------------------------------------------------------------
// String & Numeric Helpers
// ---------------------------------------------------------------------------

std::string ToLower(std::string s) {
    for (char& ch : s) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return s;
}

std::string Trim(const std::string& s) {
    size_t start = 0;
    while (start < s.size() && std::isspace(static_cast<unsigned char>(s[start]))) ++start;
    size_t end = s.size();
    while (end > start && std::isspace(static_cast<unsigned char>(s[end - 1]))) --end;
    return s.substr(start, end - start);
}

std::string DecodeXmlEntities(const std::string& in) {
    std::string out;
    out.reserve(in.size());
    for (size_t i = 0; i < in.size(); ++i) {
        if (in[i] == '&') {
            if (in.compare(i, 5, "&amp;") == 0) {
                out.push_back('&');
                i += 4;
            } else if (in.compare(i, 4, "&lt;") == 0) {
                out.push_back('<');
                i += 3;
            } else if (in.compare(i, 4, "&gt;") == 0) {
                out.push_back('>');
                i += 3;
            } else if (in.compare(i, 6, "&quot;") == 0) {
                out.push_back('"');
                i += 5;
            } else if (in.compare(i, 6, "&apos;") == 0) {
                out.push_back('\'');
                i += 5;
            } else {
                out.push_back(in[i]);
            }
        } else {
            out.push_back(in[i]);
        }
    }
    return out;
}

bool TryParseDouble(const std::string& s, double& out) {
    std::string t = Trim(s);
    if (t.empty()) return false;
    try {
        size_t idx = 0;
        double v = std::stod(t, &idx);
        if (idx != t.size() || !std::isfinite(v)) return false;
        out = v;
        return true;
    } catch (...) {
        return false;
    }
}

bool TryParseInt64(const std::string& s, int64_t& out) {
    std::string t = Trim(s);
    if (t.empty()) return false;
    try {
        size_t idx = 0;
        int64_t v = std::stoll(t, &idx);
        if (idx != t.size()) return false;
        out = v;
        return true;
    } catch (...) {
        // Accept integer-valued doubles like "1.0"
        double d = 0.0;
        if (TryParseDouble(t, d) && std::abs(d - std::round(d)) < 1e-9) {
            out = static_cast<int64_t>(std::llround(d));
            return true;
        }
        return false;
    }
}

bool TryParseBool(const std::string& s, bool& out) {
    std::string low = ToLower(Trim(s));
    if (low == "true" || low == "1") {
        out = true;
        return true;
    }
    if (low == "false" || low == "0") {
        out = false;
        return true;
    }
    return false;
}

RationalTime SecondsToRational(double seconds) {
    int64_t us = static_cast<int64_t>(std::llround(seconds * 1e6));
    return RationalTime::FromMicroseconds(us);
}

// ---------------------------------------------------------------------------
// Minimal Recursive-Descent Arithmetic Evaluator for OpenSCENARIO ${expr}
// ---------------------------------------------------------------------------

class SimpleExprEval {
public:
    explicit SimpleExprEval(const std::string& s) : s_(s) {}

    bool Eval(double& out) {
        double v = 0.0;
        if (!ParseAddSub(v)) return false;
        SkipWs();
        if (pos_ != s_.size()) return false;
        out = v;
        return std::isfinite(out);
    }

private:
    void SkipWs() {
        while (pos_ < s_.size() && std::isspace(static_cast<unsigned char>(s_[pos_]))) ++pos_;
    }

    bool ParseAddSub(double& out) {
        if (!ParseMulDiv(out)) return false;
        while (true) {
            SkipWs();
            if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) {
                char op = s_[pos_++];
                double rhs = 0.0;
                if (!ParseMulDiv(rhs)) return false;
                out = (op == '+') ? (out + rhs) : (out - rhs);
            } else {
                break;
            }
        }
        return true;
    }

    bool ParseMulDiv(double& out) {
        if (!ParseUnary(out)) return false;
        while (true) {
            SkipWs();
            if (pos_ < s_.size() && (s_[pos_] == '*' || s_[pos_] == '/')) {
                char op = s_[pos_++];
                double rhs = 0.0;
                if (!ParseUnary(rhs)) return false;
                if (op == '*') {
                    out *= rhs;
                } else {
                    if (std::abs(rhs) < 1e-15) return false;
                    out /= rhs;
                }
            } else {
                break;
            }
        }
        return true;
    }

    bool ParseUnary(double& out) {
        SkipWs();
        if (pos_ < s_.size() && s_[pos_] == '+') {
            ++pos_;
            return ParseUnary(out);
        }
        if (pos_ < s_.size() && s_[pos_] == '-') {
            ++pos_;
            if (!ParseUnary(out)) return false;
            out = -out;
            return true;
        }
        return ParsePrimary(out);
    }

    bool ParsePrimary(double& out) {
        SkipWs();
        if (pos_ < s_.size() && s_[pos_] == '(') {
            ++pos_;
            if (!ParseAddSub(out)) return false;
            SkipWs();
            if (pos_ >= s_.size() || s_[pos_] != ')') return false;
            ++pos_;
            return true;
        }
        size_t start = pos_;
        bool has_digit = false;
        while (pos_ < s_.size()) {
            char ch = s_[pos_];
            if (std::isdigit(static_cast<unsigned char>(ch))) {
                has_digit = true;
                ++pos_;
            } else if (ch == '.' || ch == 'e' || ch == 'E' ||
                       ((ch == '+' || ch == '-') && pos_ > start &&
                        (s_[pos_ - 1] == 'e' || s_[pos_ - 1] == 'E'))) {
                ++pos_;
            } else {
                break;
            }
        }
        if (!has_digit) return false;
        return TryParseDouble(s_.substr(start, pos_ - start), out);
    }

    std::string s_;
    size_t pos_ = 0;
};

// ---------------------------------------------------------------------------
// Self-Contained Pure C++17 XML DOM Parser
// ---------------------------------------------------------------------------

struct XmlNode {
    std::string tag;
    std::map<std::string, std::string> attrs;
    std::vector<XmlNode> children;

    bool HasAttr(const std::string& k) const { return attrs.find(k) != attrs.end(); }

    const XmlNode* FindChild(const std::string& name) const {
        for (const auto& c : children) {
            if (c.tag == name) return &c;
        }
        return nullptr;
    }

    std::vector<const XmlNode*> FindChildren(const std::string& name) const {
        std::vector<const XmlNode*> out;
        for (const auto& c : children) {
            if (c.tag == name) out.push_back(&c);
        }
        return out;
    }
};

class XoscXmlParser {
public:
    explicit XoscXmlParser(const std::string& src) : src_(src) {}

    bool Parse(XmlNode& root, std::string* err) {
        // Strip UTF-8 BOM if present.
        if (src_.size() >= 3 &&
            static_cast<unsigned char>(src_[0]) == 0xEF &&
            static_cast<unsigned char>(src_[1]) == 0xBB &&
            static_cast<unsigned char>(src_[2]) == 0xBF) {
            pos_ = 3;
        }
        SkipMetaAndWs();
        if (pos_ >= src_.size() || src_[pos_] != '<') {
            if (err) *err = "Expected XML root element '<OpenSCENARIO>'";
            return false;
        }
        if (!ParseElement(root, err)) return false;
        return true;
    }

private:
    void SkipWs() {
        while (pos_ < src_.size() && std::isspace(static_cast<unsigned char>(src_[pos_]))) {
            ++pos_;
        }
    }

    void SkipMetaAndWs() {
        while (pos_ < src_.size()) {
            SkipWs();
            if (pos_ + 1 < src_.size() && src_[pos_] == '<' && src_[pos_ + 1] == '?') {
                size_t end = src_.find("?>", pos_ + 2);
                pos_ = (end == std::string::npos) ? src_.size() : end + 2;
                continue;
            }
            if (pos_ + 3 < src_.size() && src_.compare(pos_, 4, "<!--") == 0) {
                size_t end = src_.find("-->", pos_ + 4);
                pos_ = (end == std::string::npos) ? src_.size() : end + 3;
                continue;
            }
            if (pos_ + 8 < src_.size() && src_.compare(pos_, 9, "<![CDATA[") == 0) {
                size_t end = src_.find("]]>", pos_ + 9);
                pos_ = (end == std::string::npos) ? src_.size() : end + 3;
                continue;
            }
            if (pos_ + 8 < src_.size() && src_.compare(pos_, 9, "<!DOCTYPE") == 0) {
                size_t end = src_.find('>', pos_ + 9);
                pos_ = (end == std::string::npos) ? src_.size() : end + 1;
                continue;
            }
            break;
        }
    }

    std::string ParseName() {
        size_t start = pos_;
        while (pos_ < src_.size()) {
            unsigned char ch = static_cast<unsigned char>(src_[pos_]);
            if (std::isalnum(ch) || ch == '_' || ch == '-' || ch == ':' || ch == '.') {
                ++pos_;
            } else {
                break;
            }
        }
        return src_.substr(start, pos_ - start);
    }

    bool ParseElement(XmlNode& node, std::string* err) {
        if (pos_ >= src_.size() || src_[pos_] != '<') {
            if (err) *err = "Expected '<' starting XML element";
            return false;
        }
        ++pos_;
        node.tag = ParseName();
        if (node.tag.empty()) {
            if (err) *err = "Empty XML tag name";
            return false;
        }

        // Parse attributes.
        while (pos_ < src_.size()) {
            SkipWs();
            if (pos_ >= src_.size()) {
                if (err) *err = "Unexpected EOF inside tag <" + node.tag + ">";
                return false;
            }
            if (src_[pos_] == '/' && pos_ + 1 < src_.size() && src_[pos_ + 1] == '>') {
                pos_ += 2;
                return true;
            }
            if (src_[pos_] == '>') {
                ++pos_;
                break;
            }
            std::string attr_name = ParseName();
            if (attr_name.empty()) {
                if (err) *err = "Invalid attribute name in <" + node.tag + ">";
                return false;
            }
            SkipWs();
            if (pos_ >= src_.size() || src_[pos_] != '=') {
                if (err) *err = "Expected '=' after attribute '" + attr_name + "' in <" + node.tag + ">";
                return false;
            }
            ++pos_;
            SkipWs();
            if (pos_ >= src_.size() || (src_[pos_] != '"' && src_[pos_] != '\'')) {
                if (err) *err = "Expected quoted value for attribute '" + attr_name + "' in <" + node.tag + ">";
                return false;
            }
            char quote = src_[pos_++];
            size_t val_start = pos_;
            size_t val_end = src_.find(quote, pos_);
            if (val_end == std::string::npos) {
                if (err) *err = "Unterminated attribute value for '" + attr_name + "' in <" + node.tag + ">";
                return false;
            }
            node.attrs[attr_name] = DecodeXmlEntities(src_.substr(val_start, val_end - val_start));
            pos_ = val_end + 1;
        }

        // Parse child elements until closing tag </node.tag>.
        while (pos_ < src_.size()) {
            SkipMetaAndWs();
            if (pos_ >= src_.size()) {
                if (err) *err = "Unclosed XML tag <" + node.tag + ">";
                return false;
            }
            if (src_[pos_] == '<') {
                if (pos_ + 1 < src_.size() && src_[pos_ + 1] == '/') {
                    pos_ += 2;
                    std::string close_tag = ParseName();
                    SkipWs();
                    if (pos_ >= src_.size() || src_[pos_] != '>') {
                        if (err) *err = "Malformed closing tag </" + close_tag + ">";
                        return false;
                    }
                    ++pos_;
                    if (close_tag != node.tag) {
                        if (err) {
                            *err = "Mismatched closing tag </" + close_tag + "> for <" + node.tag + ">";
                        }
                        return false;
                    }
                    return true;
                }
                XmlNode child;
                if (!ParseElement(child, err)) return false;
                node.children.push_back(std::move(child));
            } else {
                // Skip text content until next '<'.
                size_t next_lt = src_.find('<', pos_);
                pos_ = (next_lt == std::string::npos) ? src_.size() : next_lt;
            }
        }

        if (err) *err = "Unexpected EOF waiting for </" + node.tag + ">";
        return false;
    }

    const std::string& src_;
    size_t pos_ = 0;
};

// ---------------------------------------------------------------------------
// OpenSCENARIO Semantic Parser Context
// ---------------------------------------------------------------------------

using ParamMap = std::map<std::string, std::string>;

class XoscSemanticParser {
public:
    XoscSemanticParser(const ParamMap& overrides, XoscParseResult& result)
        : overrides_(overrides), result_(result) {}

    void ParseRoot(const XmlNode& root) {
        if (root.tag != "OpenSCENARIO") {
            AddDiag("OpenSCENARIO", root.tag,
                    "Root XML element must be <OpenSCENARIO>, got <" + root.tag + ">",
                    "/" + root.tag);
            return;
        }

        // 1. FileHeader
        if (const XmlNode* fh = root.FindChild("FileHeader")) {
            ParseFileHeader(*fh);
        } else {
            AddDiag("FileHeader", "FileHeader", "Missing required <FileHeader> element",
                    "OpenSCENARIO/FileHeader");
        }

        // 2. ParameterDeclarations (root scope)
        ParamMap params;
        if (const XmlNode* pd = root.FindChild("ParameterDeclarations")) {
            ParseParameterDeclarations(*pd, params, true);
        }
        // Apply external overrides (also adding override keys if declared or overriding defaults).
        for (const auto& kv : overrides_) {
            params[kv.first] = kv.second;
            auto pit = result_.scenario.parameters.find(kv.first);
            if (pit != result_.scenario.parameters.end()) {
                pit->second.value = kv.second;
            } else {
                result_.scenario.parameters[kv.first] = XoscParameter{kv.first, "string", kv.second};
            }
        }

        // 3. RoadNetwork
        if (const XmlNode* rn = root.FindChild("RoadNetwork")) {
            if (const XmlNode* lf = rn->FindChild("LogicFile")) {
                result_.scenario.road_network.logic_file =
                    ResolveAttr(*lf, "filepath", params, "RoadNetwork", "LogicFile",
                                "OpenSCENARIO/RoadNetwork/LogicFile");
            }
            if (const XmlNode* sgf = rn->FindChild("SceneGraphFile")) {
                result_.scenario.road_network.scene_graph_file =
                    ResolveAttr(*sgf, "filepath", params, "RoadNetwork", "SceneGraphFile",
                                "OpenSCENARIO/RoadNetwork/SceneGraphFile");
            }
        }

        // 4. Entities
        if (const XmlNode* ents = root.FindChild("Entities")) {
            ParseEntities(*ents, params);
        } else {
            AddDiag("Entities", "Entities", "Missing required <Entities> element",
                    "OpenSCENARIO/Entities");
        }

        // 5. Storyboard
        if (const XmlNode* sb = root.FindChild("Storyboard")) {
            ParseStoryboard(*sb, params);
        } else {
            AddDiag("Storyboard", "Storyboard", "Missing required <Storyboard> element",
                    "OpenSCENARIO/Storyboard");
        }
    }

private:
    void AddDiag(const std::string& entity,
                 const std::string& action_or_condition,
                 const std::string& reason,
                 const std::string& xml_path,
                 SimErrorCode code = SimErrorCode::kInvalidArgument) {
        result_.diagnostics.push_back(
            XoscDiagnostic{code, entity, action_or_condition, reason, xml_path});
    }

    std::string SubstituteParams(const std::string& raw,
                                 const ParamMap& params,
                                 const std::string& entity,
                                 const std::string& context_name,
                                 const std::string& xml_path) {
        if (raw.find('$') == std::string::npos) return raw;

        std::string out;
        out.reserve(raw.size());
        size_t i = 0;
        while (i < raw.size()) {
            if (raw[i] == '$') {
                if (i + 1 < raw.size() && raw[i + 1] == '{') {
                    size_t close = raw.find('}', i + 2);
                    if (close == std::string::npos) {
                        AddDiag(entity, context_name,
                                "Unterminated parameter expression in '" + raw + "'", xml_path);
                        return raw;
                    }
                    std::string inner = Trim(raw.substr(i + 2, close - (i + 2)));
                    // Direct ${ParamName} lookup first.
                    auto direct_it = params.find(inner);
                    if (direct_it != params.end()) {
                        out += direct_it->second;
                    } else {
                        // Substitute $Param or bare identifiers inside arithmetic expression.
                        std::string expanded;
                        size_t j = 0;
                        bool ok_sub = true;
                        while (j < inner.size()) {
                            if (inner[j] == '$') {
                                ++j;
                                size_t s0 = j;
                                while (j < inner.size() &&
                                       (std::isalnum(static_cast<unsigned char>(inner[j])) ||
                                        inner[j] == '_')) {
                                    ++j;
                                }
                                std::string pname = inner.substr(s0, j - s0);
                                auto pit = params.find(pname);
                                if (pit == params.end()) {
                                    AddDiag(entity, "$" + pname,
                                            "Undeclared parameter '$" + pname + "' in expression '" +
                                                raw + "'",
                                            xml_path);
                                    ok_sub = false;
                                    break;
                                }
                                expanded += pit->second;
                            } else if (std::isalpha(static_cast<unsigned char>(inner[j])) ||
                                       inner[j] == '_') {
                                size_t s0 = j;
                                while (j < inner.size() &&
                                       (std::isalnum(static_cast<unsigned char>(inner[j])) ||
                                        inner[j] == '_')) {
                                    ++j;
                                }
                                std::string pname = inner.substr(s0, j - s0);
                                auto pit = params.find(pname);
                                if (pit == params.end()) {
                                    AddDiag(entity, "$" + pname,
                                            "Undeclared parameter '" + pname + "' in expression '" +
                                                raw + "'",
                                            xml_path);
                                    ok_sub = false;
                                    break;
                                }
                                expanded += pit->second;
                            } else {
                                expanded.push_back(inner[j++]);
                            }
                        }
                        if (ok_sub) {
                            double val = 0.0;
                            SimpleExprEval eval(expanded);
                            if (eval.Eval(val)) {
                                std::ostringstream oss;
                                oss << val;
                                out += oss.str();
                            } else {
                                out += expanded;
                            }
                        }
                    }
                    i = close + 1;
                    continue;
                }

                // Bare $ParamName
                if (i + 1 < raw.size() &&
                    (std::isalpha(static_cast<unsigned char>(raw[i + 1])) || raw[i + 1] == '_')) {
                    size_t s0 = i + 1;
                    size_t j = s0;
                    while (j < raw.size() &&
                           (std::isalnum(static_cast<unsigned char>(raw[j])) || raw[j] == '_')) {
                        ++j;
                    }
                    std::string pname = raw.substr(s0, j - s0);
                    auto pit = params.find(pname);
                    if (pit == params.end()) {
                        AddDiag(entity, "$" + pname,
                                "Undeclared parameter reference '$" + pname + "'", xml_path);
                        out += raw.substr(i, j - i);
                    } else {
                        out += pit->second;
                    }
                    i = j;
                    continue;
                }
            }
            out.push_back(raw[i++]);
        }
        return out;
    }

    std::string ResolveAttr(const XmlNode& node,
                            const std::string& attr,
                            const ParamMap& params,
                            const std::string& entity,
                            const std::string& context_name,
                            const std::string& xml_path,
                            const std::string& def = "") {
        auto it = node.attrs.find(attr);
        if (it == node.attrs.end()) return def;
        return SubstituteParams(it->second, params, entity, context_name, xml_path);
    }

    double ResolveDoubleAttr(const XmlNode& node,
                             const std::string& attr,
                             const ParamMap& params,
                             const std::string& entity,
                             const std::string& context_name,
                             const std::string& xml_path,
                             bool required,
                             double def = 0.0) {
        auto it = node.attrs.find(attr);
        if (it == node.attrs.end()) {
            if (required) {
                AddDiag(entity, context_name,
                        "Missing required numeric attribute '" + attr + "'", xml_path);
            }
            return def;
        }
        std::string resolved = SubstituteParams(it->second, params, entity, context_name, xml_path);
        double v = def;
        if (!TryParseDouble(resolved, v)) {
            AddDiag(entity, context_name,
                    "Invalid numeric value '" + resolved + "' for attribute '" + attr + "'",
                    xml_path);
            return def;
        }
        return v;
    }

    int64_t ResolveInt64Attr(const XmlNode& node,
                             const std::string& attr,
                             const ParamMap& params,
                             const std::string& entity,
                             const std::string& context_name,
                             const std::string& xml_path,
                             bool required,
                             int64_t def = 0) {
        auto it = node.attrs.find(attr);
        if (it == node.attrs.end()) {
            if (required) {
                AddDiag(entity, context_name,
                        "Missing required integer attribute '" + attr + "'", xml_path);
            }
            return def;
        }
        std::string resolved = SubstituteParams(it->second, params, entity, context_name, xml_path);
        int64_t v = def;
        if (!TryParseInt64(resolved, v)) {
            AddDiag(entity, context_name,
                    "Invalid integer value '" + resolved + "' for attribute '" + attr + "'",
                    xml_path);
            return def;
        }
        return v;
    }

    void ParseFileHeader(const XmlNode& fh) {
        int64_t maj = 1;
        int64_t min = 0;
        if (fh.HasAttr("revMajor")) {
            TryParseInt64(fh.attrs.at("revMajor"), maj);
        }
        if (fh.HasAttr("revMinor")) {
            TryParseInt64(fh.attrs.at("revMinor"), min);
        }
        if (maj != 1) {
            AddDiag("FileHeader", "revMajor",
                    "Unsupported OpenSCENARIO revMajor=" + std::to_string(maj) +
                        " (only OpenSCENARIO 1.x is supported)",
                    "OpenSCENARIO/FileHeader");
        }
        result_.scenario.header.rev_major = static_cast<uint32_t>(std::max<int64_t>(0, maj));
        result_.scenario.header.rev_minor = static_cast<uint32_t>(std::max<int64_t>(0, min));
        if (fh.HasAttr("date")) result_.scenario.header.date = fh.attrs.at("date");
        if (fh.HasAttr("description")) {
            result_.scenario.header.description = fh.attrs.at("description");
        }
        if (fh.HasAttr("author")) result_.scenario.header.author = fh.attrs.at("author");
    }

    void ParseParameterDeclarations(const XmlNode& pd, ParamMap& params, bool record_on_scenario) {
        for (const XmlNode* decl : pd.FindChildren("ParameterDeclaration")) {
            std::string name = decl->HasAttr("name") ? decl->attrs.at("name") : "";
            std::string type =
                decl->HasAttr("parameterType") ? decl->attrs.at("parameterType") : "string";
            std::string value = decl->HasAttr("value") ? decl->attrs.at("value") : "";
            if (name.empty()) {
                AddDiag("ParameterDeclarations", "ParameterDeclaration",
                        "ParameterDeclaration missing 'name' attribute",
                        "OpenSCENARIO/ParameterDeclarations");
                continue;
            }
            // Allow parameters to reference earlier declared parameters.
            value = SubstituteParams(value, params, "ParameterDeclarations", name,
                                     "OpenSCENARIO/ParameterDeclarations/" + name);
            params[name] = value;
            if (record_on_scenario) {
                result_.scenario.parameters[name] = XoscParameter{name, type, value};
            }
        }
    }

    void ParseEntities(const XmlNode& ents, const ParamMap& params) {
        for (const XmlNode& child : ents.children) {
            if (child.tag == "EntitySelection") {
                AddDiag("Entities", "EntitySelection",
                        "Unsupported <EntitySelection> element in <Entities>",
                        "OpenSCENARIO/Entities/EntitySelection");
                continue;
            }
            if (child.tag != "ScenarioObject") {
                AddDiag("Entities", child.tag,
                        "Unsupported element <" + child.tag + "> in <Entities>",
                        "OpenSCENARIO/Entities/" + child.tag);
                continue;
            }
            std::string obj_name = ResolveAttr(child, "name", params, "Entities", "ScenarioObject",
                                               "OpenSCENARIO/Entities/ScenarioObject");
            if (obj_name.empty()) {
                AddDiag("Entities", "ScenarioObject", "ScenarioObject missing 'name' attribute",
                        "OpenSCENARIO/Entities/ScenarioObject");
                continue;
            }
            if (!declared_entities_.insert(obj_name).second) {
                AddDiag(obj_name, "ScenarioObject", "Duplicate ScenarioObject name '" + obj_name + "'",
                        "OpenSCENARIO/Entities/ScenarioObject[@name='" + obj_name + "']");
                continue;
            }

            XoscEntity entity;
            entity.name = obj_name;
            std::string path = "OpenSCENARIO/Entities/ScenarioObject[@name='" + obj_name + "']";

            const XmlNode* obj_def = nullptr;
            if (const XmlNode* veh = child.FindChild("Vehicle")) {
                entity.kind = XoscEntityKind::kVehicle;
                obj_def = veh;
                entity.category =
                    ResolveAttr(*veh, "vehicleCategory", params, obj_name, "Vehicle", path, "car");
                entity.mass_kg = ResolveDoubleAttr(*veh, "mass", params, obj_name, "Vehicle", path,
                                                   false, 1500.0);
            } else if (const XmlNode* ped = child.FindChild("Pedestrian")) {
                entity.kind = XoscEntityKind::kPedestrian;
                obj_def = ped;
                entity.category = ResolveAttr(*ped, "pedestrianCategory", params, obj_name,
                                              "Pedestrian", path, "pedestrian");
                entity.mass_kg = ResolveDoubleAttr(*ped, "mass", params, obj_name, "Pedestrian",
                                                   path, false, 75.0);
                entity.bounding_box.length_m = 0.6;
                entity.bounding_box.width_m = 0.6;
                entity.bounding_box.height_m = 1.75;
                entity.bounding_box.center = {0.0f, 0.0f, 0.875f};
                entity.performance.max_speed_mps = 3.0;
                entity.performance.max_acceleration_mps2 = 2.0;
                entity.performance.max_deceleration_mps2 = 3.0;
            } else if (const XmlNode* misc = child.FindChild("MiscObject")) {
                entity.kind = XoscEntityKind::kMiscObject;
                obj_def = misc;
                entity.category = ResolveAttr(*misc, "miscObjectCategory", params, obj_name,
                                              "MiscObject", path, "obstacle");
                entity.mass_kg = ResolveDoubleAttr(*misc, "mass", params, obj_name, "MiscObject",
                                                   path, false, 100.0);
            } else if (child.FindChild("CatalogReference")) {
                AddDiag(obj_name, "CatalogReference",
                        "CatalogReference in ScenarioObject is not supported; define inline "
                        "<Vehicle>, <Pedestrian>, or <MiscObject>",
                        path + "/CatalogReference");
                continue;
            } else {
                AddDiag(obj_name, "ScenarioObject",
                        "ScenarioObject must contain <Vehicle>, <Pedestrian>, or <MiscObject>",
                        path);
                continue;
            }

            if (obj_def) {
                entity.object_name =
                    ResolveAttr(*obj_def, "name", params, obj_name, obj_def->tag, path, obj_name);

                // Parse scoped ParameterDeclarations if present on Vehicle/Pedestrian.
                ParamMap local_params = params;
                if (const XmlNode* lpd = obj_def->FindChild("ParameterDeclarations")) {
                    ParseParameterDeclarations(*lpd, local_params, false);
                }

                if (const XmlNode* bb = obj_def->FindChild("BoundingBox")) {
                    if (const XmlNode* ctr = bb->FindChild("Center")) {
                        double cx = ResolveDoubleAttr(*ctr, "x", local_params, obj_name,
                                                      "BoundingBox/Center", path, false, 0.0);
                        double cy = ResolveDoubleAttr(*ctr, "y", local_params, obj_name,
                                                      "BoundingBox/Center", path, false, 0.0);
                        double cz = ResolveDoubleAttr(*ctr, "z", local_params, obj_name,
                                                      "BoundingBox/Center", path, false, 0.75);
                        entity.bounding_box.center = {
                            static_cast<float>(cx), static_cast<float>(cy), static_cast<float>(cz)};
                    }
                    if (const XmlNode* dims = bb->FindChild("Dimensions")) {
                        entity.bounding_box.width_m = ResolveDoubleAttr(
                            *dims, "width", local_params, obj_name, "BoundingBox/Dimensions", path,
                            false, entity.bounding_box.width_m);
                        entity.bounding_box.length_m = ResolveDoubleAttr(
                            *dims, "length", local_params, obj_name, "BoundingBox/Dimensions", path,
                            false, entity.bounding_box.length_m);
                        entity.bounding_box.height_m = ResolveDoubleAttr(
                            *dims, "height", local_params, obj_name, "BoundingBox/Dimensions", path,
                            false, entity.bounding_box.height_m);
                    }
                }

                if (const XmlNode* perf = obj_def->FindChild("Performance")) {
                    entity.performance.max_speed_mps = ResolveDoubleAttr(
                        *perf, "maxSpeed", local_params, obj_name, "Performance", path, false,
                        entity.performance.max_speed_mps);
                    entity.performance.max_acceleration_mps2 = ResolveDoubleAttr(
                        *perf, "maxAcceleration", local_params, obj_name, "Performance", path,
                        false, entity.performance.max_acceleration_mps2);
                    entity.performance.max_deceleration_mps2 = ResolveDoubleAttr(
                        *perf, "maxDeceleration", local_params, obj_name, "Performance", path,
                        false, entity.performance.max_deceleration_mps2);
                }

                if (const XmlNode* props = obj_def->FindChild("Properties")) {
                    for (const XmlNode* prop : props->FindChildren("Property")) {
                        std::string pname = ResolveAttr(*prop, "name", local_params, obj_name,
                                                        "Property", path);
                        std::string pval = ResolveAttr(*prop, "value", local_params, obj_name,
                                                       "Property", path);
                        if (!pname.empty()) {
                            entity.properties[pname] = pval;
                        }
                    }
                }
            }

            // Detect ego entity by name or explicit role/is_ego property.
            std::string lower_name = ToLower(entity.name);
            entity.is_ego = (lower_name == "ego" || lower_name == "ego_vehicle");
            auto role_it = entity.properties.find("role");
            if (role_it != entity.properties.end() && ToLower(role_it->second) == "ego") {
                entity.is_ego = true;
            }
            auto ego_it = entity.properties.find("is_ego");
            if (ego_it != entity.properties.end()) {
                bool flag = false;
                if (TryParseBool(ego_it->second, flag)) entity.is_ego = flag;
            }

            result_.scenario.entities.push_back(std::move(entity));
        }
    }

    void ValidateEntityRef(const std::string& ref,
                           const std::string& context_name,
                           const std::string& xml_path) {
        if (ref.empty()) {
            AddDiag("<missing>", context_name, "Missing required entityRef attribute", xml_path);
            return;
        }
        if (declared_entities_.find(ref) == declared_entities_.end()) {
            AddDiag(ref, context_name,
                    "Referenced entity '" + ref + "' is not declared in <Entities>", xml_path);
        }
    }

    XoscPosition ParsePosition(const XmlNode& pos_node,
                               const ParamMap& params,
                               const std::string& entity,
                               const std::string& xml_path) {
        XoscPosition pos;
        if (pos_node.children.empty()) {
            AddDiag(entity, "Position", "<Position> element has no child position specification",
                    xml_path);
            return pos;
        }
        const XmlNode& sub = pos_node.children.front();
        std::string sub_path = xml_path + "/" + sub.tag;

        if (sub.tag == "WorldPosition") {
            pos.kind = XoscPositionKind::kWorld;
            pos.x = ResolveDoubleAttr(sub, "x", params, entity, "WorldPosition", sub_path, true, 0.0);
            pos.y = ResolveDoubleAttr(sub, "y", params, entity, "WorldPosition", sub_path, true, 0.0);
            pos.z = ResolveDoubleAttr(sub, "z", params, entity, "WorldPosition", sub_path, false, 0.0);
            pos.h = ResolveDoubleAttr(sub, "h", params, entity, "WorldPosition", sub_path, false, 0.0);
            pos.p = ResolveDoubleAttr(sub, "p", params, entity, "WorldPosition", sub_path, false, 0.0);
            pos.r = ResolveDoubleAttr(sub, "r", params, entity, "WorldPosition", sub_path, false, 0.0);
            return pos;
        }

        if (sub.tag == "LanePosition") {
            pos.kind = XoscPositionKind::kLane;
            pos.road_id =
                ResolveInt64Attr(sub, "roadId", params, entity, "LanePosition", sub_path, true, 1);
            pos.lane_id = static_cast<int32_t>(ResolveInt64Attr(
                sub, "laneId", params, entity, "LanePosition", sub_path, true, -1));
            pos.s = ResolveDoubleAttr(sub, "s", params, entity, "LanePosition", sub_path, true, 0.0);
            pos.offset = ResolveDoubleAttr(sub, "offset", params, entity, "LanePosition", sub_path,
                                           false, 0.0);
            if (const XmlNode* ori = sub.FindChild("Orientation")) {
                pos.orientation.specified = true;
                std::string otype =
                    ResolveAttr(*ori, "type", params, entity, "Orientation", sub_path, "relative");
                pos.orientation.is_relative = (ToLower(otype) != "absolute");
                pos.orientation.h = ResolveDoubleAttr(*ori, "h", params, entity, "Orientation",
                                                      sub_path, false, 0.0);
                pos.orientation.p = ResolveDoubleAttr(*ori, "p", params, entity, "Orientation",
                                                      sub_path, false, 0.0);
                pos.orientation.r = ResolveDoubleAttr(*ori, "r", params, entity, "Orientation",
                                                      sub_path, false, 0.0);
            }
            return pos;
        }

        if (sub.tag == "RoadPosition") {
            pos.kind = XoscPositionKind::kRoad;
            pos.road_id =
                ResolveInt64Attr(sub, "roadId", params, entity, "RoadPosition", sub_path, true, 1);
            pos.s = ResolveDoubleAttr(sub, "s", params, entity, "RoadPosition", sub_path, true, 0.0);
            pos.offset =
                ResolveDoubleAttr(sub, "t", params, entity, "RoadPosition", sub_path, true, 0.0);
            if (const XmlNode* ori = sub.FindChild("Orientation")) {
                pos.orientation.specified = true;
                std::string otype =
                    ResolveAttr(*ori, "type", params, entity, "Orientation", sub_path, "relative");
                pos.orientation.is_relative = (ToLower(otype) != "absolute");
                pos.orientation.h = ResolveDoubleAttr(*ori, "h", params, entity, "Orientation",
                                                      sub_path, false, 0.0);
                pos.orientation.p = ResolveDoubleAttr(*ori, "p", params, entity, "Orientation",
                                                      sub_path, false, 0.0);
                pos.orientation.r = ResolveDoubleAttr(*ori, "r", params, entity, "Orientation",
                                                      sub_path, false, 0.0);
            }
            return pos;
        }

        AddDiag(entity, sub.tag,
                "Unsupported Position type '" + sub.tag +
                    "': only WorldPosition, LanePosition, and RoadPosition are supported",
                sub_path);
        return pos;
    }

    XoscTransitionDynamics ParseTransitionDynamics(const XmlNode& dyn_node,
                                                   const ParamMap& params,
                                                   const std::string& entity,
                                                   const std::string& xml_path) {
        XoscTransitionDynamics td;
        td.dynamics_shape = ResolveAttr(dyn_node, "dynamicsShape", params, entity, dyn_node.tag,
                                        xml_path, "linear");
        td.dynamics_dimension = ResolveAttr(dyn_node, "dynamicsDimension", params, entity,
                                            dyn_node.tag, xml_path, "time");
        td.value =
            ResolveDoubleAttr(dyn_node, "value", params, entity, dyn_node.tag, xml_path, true, 0.0);

        std::string dim = ToLower(td.dynamics_dimension);
        if (dim != "time" && dim != "distance" && dim != "rate") {
            AddDiag(entity, dyn_node.tag,
                    "Unsupported dynamicsDimension '" + td.dynamics_dimension +
                        "' (expected time, distance, or rate)",
                    xml_path);
        }
        return td;
    }

    bool ParsePrivateAction(const XmlNode& pa_node,
                            const ParamMap& params,
                            const std::string& entity,
                            const std::string& action_name,
                            const std::string& xml_path,
                            XoscAction& out_action) {
        if (pa_node.children.empty()) {
            AddDiag(entity, "PrivateAction", "<PrivateAction> has no child action", xml_path);
            return false;
        }
        const XmlNode& sub = pa_node.children.front();
        std::string sub_path = xml_path + "/" + sub.tag;
        out_action.name = action_name.empty() ? sub.tag : action_name;
        out_action.entity_ref = entity;

        // 1. TeleportAction
        if (sub.tag == "TeleportAction") {
            out_action.kind = XoscActionKind::kTeleport;
            const XmlNode* pos = sub.FindChild("Position");
            if (!pos) {
                AddDiag(entity, "TeleportAction", "TeleportAction missing required <Position>",
                        sub_path);
                return false;
            }
            out_action.teleport_position =
                ParsePosition(*pos, params, entity, sub_path + "/Position");
            return true;
        }

        // 2. LongitudinalAction -> SpeedAction
        if (sub.tag == "LongitudinalAction") {
            if (sub.children.empty()) {
                AddDiag(entity, "LongitudinalAction",
                        "<LongitudinalAction> has no child action", sub_path);
                return false;
            }
            const XmlNode& lsub = sub.children.front();
            std::string lpath = sub_path + "/" + lsub.tag;
            if (lsub.tag != "SpeedAction") {
                AddDiag(entity, lsub.tag,
                        "Unsupported LongitudinalAction '" + lsub.tag +
                            "': only SpeedAction is supported",
                        lpath);
                return false;
            }
            out_action.kind = XoscActionKind::kSpeed;
            if (const XmlNode* dyn = lsub.FindChild("SpeedActionDynamics")) {
                out_action.dynamics =
                    ParseTransitionDynamics(*dyn, params, entity, lpath + "/SpeedActionDynamics");
            }
            const XmlNode* tgt = lsub.FindChild("SpeedActionTarget");
            if (!tgt || tgt->children.empty()) {
                AddDiag(entity, "SpeedAction", "SpeedAction missing <SpeedActionTarget>", lpath);
                return false;
            }
            const XmlNode& tsub = tgt->children.front();
            if (tsub.tag == "AbsoluteTargetSpeed") {
                out_action.is_relative_speed = false;
                out_action.target_speed_mps = ResolveDoubleAttr(
                    tsub, "value", params, entity, "AbsoluteTargetSpeed",
                    lpath + "/SpeedActionTarget/AbsoluteTargetSpeed", true, 0.0);
            } else if (tsub.tag == "RelativeTargetSpeed") {
                out_action.is_relative_speed = true;
                out_action.speed_ref_entity = ResolveAttr(
                    tsub, "entityRef", params, entity, "RelativeTargetSpeed",
                    lpath + "/SpeedActionTarget/RelativeTargetSpeed");
                ValidateEntityRef(out_action.speed_ref_entity, "RelativeTargetSpeed",
                                  lpath + "/SpeedActionTarget/RelativeTargetSpeed");
                out_action.relative_speed_type = ResolveAttr(
                    tsub, "speedTargetValueType", params, entity, "RelativeTargetSpeed",
                    lpath + "/SpeedActionTarget/RelativeTargetSpeed", "delta");
                out_action.target_speed_mps = ResolveDoubleAttr(
                    tsub, "value", params, entity, "RelativeTargetSpeed",
                    lpath + "/SpeedActionTarget/RelativeTargetSpeed", true, 0.0);
            } else {
                AddDiag(entity, tsub.tag,
                        "Unsupported SpeedActionTarget '" + tsub.tag + "'",
                        lpath + "/SpeedActionTarget/" + tsub.tag);
                return false;
            }
            return true;
        }

        // 3. LateralAction -> LaneChangeAction / LaneOffsetAction
        if (sub.tag == "LateralAction") {
            if (sub.children.empty()) {
                AddDiag(entity, "LateralAction", "<LateralAction> has no child action", sub_path);
                return false;
            }
            const XmlNode& lsub = sub.children.front();
            std::string lpath = sub_path + "/" + lsub.tag;
            if (lsub.tag == "LaneChangeAction") {
                out_action.kind = XoscActionKind::kLaneChange;
                out_action.target_lane_offset_m = ResolveDoubleAttr(
                    lsub, "targetLaneOffset", params, entity, "LaneChangeAction", lpath, false, 0.0);
                if (const XmlNode* dyn = lsub.FindChild("LaneChangeActionDynamics")) {
                    out_action.dynamics = ParseTransitionDynamics(
                        *dyn, params, entity, lpath + "/LaneChangeActionDynamics");
                }
                const XmlNode* tgt = lsub.FindChild("LaneChangeTarget");
                if (!tgt || tgt->children.empty()) {
                    AddDiag(entity, "LaneChangeAction",
                            "LaneChangeAction missing <LaneChangeTarget>", lpath);
                    return false;
                }
                const XmlNode& tsub = tgt->children.front();
                if (tsub.tag == "AbsoluteTargetLane") {
                    out_action.is_relative_lane = false;
                    out_action.target_lane_id = static_cast<int32_t>(ResolveInt64Attr(
                        tsub, "value", params, entity, "AbsoluteTargetLane",
                        lpath + "/LaneChangeTarget/AbsoluteTargetLane", true, -1));
                } else if (tsub.tag == "RelativeTargetLane") {
                    out_action.is_relative_lane = true;
                    out_action.lane_ref_entity = ResolveAttr(
                        tsub, "entityRef", params, entity, "RelativeTargetLane",
                        lpath + "/LaneChangeTarget/RelativeTargetLane");
                    ValidateEntityRef(out_action.lane_ref_entity, "RelativeTargetLane",
                                      lpath + "/LaneChangeTarget/RelativeTargetLane");
                    out_action.relative_lane_delta = static_cast<int32_t>(ResolveInt64Attr(
                        tsub, "value", params, entity, "RelativeTargetLane",
                        lpath + "/LaneChangeTarget/RelativeTargetLane", true, 0));
                } else {
                    AddDiag(entity, tsub.tag,
                            "Unsupported LaneChangeTarget '" + tsub.tag + "'",
                            lpath + "/LaneChangeTarget/" + tsub.tag);
                    return false;
                }
                return true;
            }

            if (lsub.tag == "LaneOffsetAction") {
                out_action.kind = XoscActionKind::kLaneOffset;
                if (const XmlNode* dyn = lsub.FindChild("LaneOffsetActionDynamics")) {
                    out_action.dynamics.dynamics_shape = ResolveAttr(
                        *dyn, "dynamicsShape", params, entity, "LaneOffsetActionDynamics",
                        lpath + "/LaneOffsetActionDynamics", "sinusoidal");
                    out_action.max_lateral_acc = ResolveDoubleAttr(
                        *dyn, "maxLateralAcc", params, entity, "LaneOffsetActionDynamics",
                        lpath + "/LaneOffsetActionDynamics", false, 2.0);
                }
                const XmlNode* tgt = lsub.FindChild("LaneOffsetTarget");
                if (!tgt || tgt->children.empty()) {
                    AddDiag(entity, "LaneOffsetAction",
                            "LaneOffsetAction missing <LaneOffsetTarget>", lpath);
                    return false;
                }
                const XmlNode& tsub = tgt->children.front();
                if (tsub.tag == "AbsoluteTargetLaneOffset") {
                    out_action.is_relative_lane_offset = false;
                    out_action.lane_offset_m = ResolveDoubleAttr(
                        tsub, "value", params, entity, "AbsoluteTargetLaneOffset",
                        lpath + "/LaneOffsetTarget/AbsoluteTargetLaneOffset", true, 0.0);
                } else if (tsub.tag == "RelativeTargetLaneOffset") {
                    out_action.is_relative_lane_offset = true;
                    out_action.lane_offset_ref_entity = ResolveAttr(
                        tsub, "entityRef", params, entity, "RelativeTargetLaneOffset",
                        lpath + "/LaneOffsetTarget/RelativeTargetLaneOffset");
                    ValidateEntityRef(out_action.lane_offset_ref_entity, "RelativeTargetLaneOffset",
                                      lpath + "/LaneOffsetTarget/RelativeTargetLaneOffset");
                    out_action.lane_offset_m = ResolveDoubleAttr(
                        tsub, "value", params, entity, "RelativeTargetLaneOffset",
                        lpath + "/LaneOffsetTarget/RelativeTargetLaneOffset", true, 0.0);
                } else {
                    AddDiag(entity, tsub.tag,
                            "Unsupported LaneOffsetTarget '" + tsub.tag + "'",
                            lpath + "/LaneOffsetTarget/" + tsub.tag);
                    return false;
                }
                return true;
            }

            AddDiag(entity, lsub.tag,
                    "Unsupported LateralAction '" + lsub.tag +
                        "': only LaneChangeAction and LaneOffsetAction are supported",
                    lpath);
            return false;
        }

        // 4. RoutingAction -> FollowTrajectoryAction
        if (sub.tag == "RoutingAction") {
            if (sub.children.empty()) {
                AddDiag(entity, "RoutingAction", "<RoutingAction> has no child action", sub_path);
                return false;
            }
            const XmlNode& rsub = sub.children.front();
            std::string rpath = sub_path + "/" + rsub.tag;
            if (rsub.tag != "FollowTrajectoryAction") {
                AddDiag(entity, rsub.tag,
                        "Unsupported RoutingAction '" + rsub.tag +
                            "': only FollowTrajectoryAction is supported",
                        rpath);
                return false;
            }
            out_action.kind = XoscActionKind::kFollowTrajectory;

            // TimeReference check (must provide explicit Timing, not None).
            if (const XmlNode* tref = rsub.FindChild("TimeReference")) {
                if (tref->FindChild("None")) {
                    AddDiag(entity, "FollowTrajectoryAction",
                            "FollowTrajectoryAction with <TimeReference><None/></TimeReference> "
                            "is not supported; timed trajectories require <Timing>",
                            rpath + "/TimeReference/None");
                    return false;
                }
                if (const XmlNode* timing = tref->FindChild("Timing")) {
                    std::string dom = ResolveAttr(*timing, "domainAbsoluteRelative", params, entity,
                                                  "Timing", rpath + "/TimeReference/Timing",
                                                  "relative");
                    out_action.timing_relative = (ToLower(dom) != "absolute");
                    out_action.timing_scale = ResolveDoubleAttr(
                        *timing, "scale", params, entity, "Timing",
                        rpath + "/TimeReference/Timing", false, 1.0);
                    out_action.timing_offset_s = ResolveDoubleAttr(
                        *timing, "offset", params, entity, "Timing",
                        rpath + "/TimeReference/Timing", false, 0.0);
                }
            }

            if (const XmlNode* fm = rsub.FindChild("TrajectoryFollowingMode")) {
                out_action.following_mode = ResolveAttr(
                    *fm, "followingMode", params, entity, "TrajectoryFollowingMode",
                    rpath + "/TrajectoryFollowingMode", "position");
                std::string fml = ToLower(out_action.following_mode);
                if (fml != "position" && fml != "follow") {
                    AddDiag(entity, "FollowTrajectoryAction",
                            "Unsupported TrajectoryFollowingMode '" + out_action.following_mode +
                                "'",
                            rpath + "/TrajectoryFollowingMode");
                    return false;
                }
            }

            // OpenSCENARIO 1.1/1.2 puts <Trajectory> under <TrajectoryRef> or directly under <FollowTrajectoryAction>.
            const XmlNode* traj = rsub.FindChild("Trajectory");
            if (!traj) {
                if (const XmlNode* tref = rsub.FindChild("TrajectoryRef")) {
                    traj = tref->FindChild("Trajectory");
                    if (!traj && tref->FindChild("CatalogReference")) {
                        AddDiag(entity, "FollowTrajectoryAction",
                                "CatalogReference inside TrajectoryRef is not supported",
                                rpath + "/TrajectoryRef/CatalogReference");
                        return false;
                    }
                }
            }
            if (!traj) {
                AddDiag(entity, "FollowTrajectoryAction",
                        "FollowTrajectoryAction missing inline <Trajectory>", rpath);
                return false;
            }
            out_action.trajectory_name =
                ResolveAttr(*traj, "name", params, entity, "Trajectory", rpath + "/Trajectory");
            if (traj->HasAttr("closed")) {
                std::string cs = ResolveAttr(*traj, "closed", params, entity, "Trajectory",
                                             rpath + "/Trajectory");
                TryParseBool(cs, out_action.trajectory_closed);
            }

            const XmlNode* shape = traj->FindChild("Shape");
            if (!shape || shape->children.empty()) {
                AddDiag(entity, "FollowTrajectoryAction", "<Trajectory> missing <Shape>",
                        rpath + "/Trajectory/Shape");
                return false;
            }
            const XmlNode& shape_sub = shape->children.front();
            if (shape_sub.tag != "Polyline") {
                AddDiag(entity, "FollowTrajectoryAction",
                        "Unsupported Trajectory shape '" + shape_sub.tag +
                            "': only Polyline with timed Vertices is supported",
                        rpath + "/Trajectory/Shape/" + shape_sub.tag);
                return false;
            }
            for (const XmlNode* vtx : shape_sub.FindChildren("Vertex")) {
                XoscTrajectoryVertex tv;
                if (!vtx->HasAttr("time")) {
                    AddDiag(entity, "FollowTrajectoryAction",
                            "Polyline <Vertex> missing required 'time' attribute",
                            rpath + "/Trajectory/Shape/Polyline/Vertex");
                    return false;
                }
                tv.time_s = ResolveDoubleAttr(*vtx, "time", params, entity, "Vertex",
                                              rpath + "/Trajectory/Shape/Polyline/Vertex", true, 0.0);
                const XmlNode* vpos = vtx->FindChild("Position");
                if (!vpos) {
                    AddDiag(entity, "FollowTrajectoryAction",
                            "Polyline <Vertex> missing <Position>",
                            rpath + "/Trajectory/Shape/Polyline/Vertex");
                    return false;
                }
                tv.position = ParsePosition(*vpos, params, entity,
                                            rpath + "/Trajectory/Shape/Polyline/Vertex/Position");
                out_action.trajectory_vertices.push_back(std::move(tv));
            }
            if (out_action.trajectory_vertices.empty()) {
                AddDiag(entity, "FollowTrajectoryAction",
                        "FollowTrajectoryAction <Polyline> must contain at least one <Vertex>",
                        rpath + "/Trajectory/Shape/Polyline");
                return false;
            }
            return true;
        }

        // Strict rejection for ANY other PrivateAction (e.g., ControllerAction,
        // ActivateControllerAction, SynchronizeAction, VisibilityAction, CustomUnsupportedAction).
        AddDiag(entity, sub.tag,
                "Unsupported PrivateAction '" + sub.tag +
                    "': supported PrivateActions are TeleportAction, "
                    "LongitudinalAction/SpeedAction, LateralAction/(LaneChangeAction|"
                    "LaneOffsetAction), and RoutingAction/FollowTrajectoryAction",
                sub_path);
        return false;
    }

    bool ParseComparisonRule(const std::string& rule_str,
                             ComparisonRule& out_rule,
                             const std::string& entity,
                             const std::string& cond_name,
                             const std::string& xml_path) {
        if (rule_str == "equalTo") {
            out_rule = ComparisonRule::kEqualTo;
            return true;
        }
        if (rule_str == "greaterThan") {
            out_rule = ComparisonRule::kGreaterThan;
            return true;
        }
        if (rule_str == "greaterOrEqual") {
            out_rule = ComparisonRule::kGreaterOrEqual;
            return true;
        }
        if (rule_str == "lessThan") {
            out_rule = ComparisonRule::kLessThan;
            return true;
        }
        if (rule_str == "lessOrEqual") {
            out_rule = ComparisonRule::kLessOrEqual;
            return true;
        }
        if (rule_str == "notEqualTo") {
            out_rule = ComparisonRule::kNotEqualTo;
            return true;
        }
        AddDiag(entity, cond_name,
                "Unsupported comparison rule '" + rule_str + "'", xml_path);
        return false;
    }

    bool ParseConditionEdge(const std::string& edge_str,
                            ConditionEdge& out_edge,
                            const std::string& entity,
                            const std::string& cond_name,
                            const std::string& xml_path) {
        if (edge_str.empty() || edge_str == "rising") {
            out_edge = ConditionEdge::kRising;
            return true;
        }
        if (edge_str == "falling") {
            out_edge = ConditionEdge::kFalling;
            return true;
        }
        if (edge_str == "risingOrFalling") {
            out_edge = ConditionEdge::kRisingOrFalling;
            return true;
        }
        if (edge_str == "none") {
            out_edge = ConditionEdge::kNone;
            return true;
        }
        AddDiag(entity, cond_name, "Unsupported conditionEdge '" + edge_str + "'", xml_path);
        return false;
    }

    bool ParseStoryboardStateAttr(const std::string& state_str,
                                  StoryboardElementState& out_state,
                                  const std::string& entity,
                                  const std::string& cond_name,
                                  const std::string& xml_path) {
        if (state_str == "standbyState" || state_str == "standby") {
            out_state = StoryboardElementState::kStandby;
            return true;
        }
        if (state_str == "runningState" || state_str == "running" ||
            state_str == "startTransition") {
            out_state = StoryboardElementState::kRunning;
            return true;
        }
        if (state_str == "completeState" || state_str == "complete" ||
            state_str == "stopTransition") {
            out_state = StoryboardElementState::kComplete;
            return true;
        }
        if (state_str == "endTransition") {
            out_state = StoryboardElementState::kEndTransition;
            return true;
        }
        AddDiag(entity, cond_name,
                "Unsupported StoryboardElementState '" + state_str + "'", xml_path);
        return false;
    }

    XoscTrigger ParseTrigger(const XmlNode& trig_node,
                             const ParamMap& params,
                             const std::string& scope_entity,
                             const std::string& xml_path) {
        XoscTrigger trig;
        for (const XmlNode& child : trig_node.children) {
            if (child.tag != "ConditionGroup") {
                AddDiag(scope_entity, child.tag,
                        "Unexpected element <" + child.tag + "> inside <" + trig_node.tag + ">",
                        xml_path + "/" + child.tag);
                continue;
            }
            XoscConditionGroup grp;
            for (const XmlNode& cnode : child.children) {
                if (cnode.tag != "Condition") {
                    AddDiag(scope_entity, cnode.tag,
                            "Unexpected element <" + cnode.tag + "> inside <ConditionGroup>",
                            xml_path + "/ConditionGroup/" + cnode.tag);
                    continue;
                }
                XoscCondition cond;
                cond.name = ResolveAttr(cnode, "name", params, scope_entity, "Condition",
                                        xml_path + "/Condition", "unnamed_condition");
                std::string cpath = xml_path + "/Condition[@name='" + cond.name + "']";
                cond.delay_s = ResolveDoubleAttr(cnode, "delay", params, scope_entity, cond.name,
                                                 cpath, false, 0.0);
                if (cond.delay_s < 0.0) {
                    AddDiag(scope_entity, cond.name, "Condition delay must be >= 0", cpath);
                }
                std::string edge_str = ResolveAttr(cnode, "conditionEdge", params, scope_entity,
                                                   cond.name, cpath, "rising");
                ParseConditionEdge(edge_str, cond.edge, scope_entity, cond.name, cpath);

                if (const XmlNode* by_val = cnode.FindChild("ByValueCondition")) {
                    if (by_val->children.empty()) {
                        AddDiag(scope_entity, "ByValueCondition",
                                "<ByValueCondition> has no child condition", cpath);
                        continue;
                    }
                    const XmlNode& vc = by_val->children.front();
                    std::string vpath = cpath + "/ByValueCondition/" + vc.tag;
                    if (vc.tag == "SimulationTimeCondition") {
                        cond.kind = ConditionKind::kSimulationTime;
                        cond.threshold = ResolveDoubleAttr(vc, "value", params, scope_entity,
                                                           "SimulationTimeCondition", vpath, true,
                                                           0.0);
                        std::string rstr = ResolveAttr(vc, "rule", params, scope_entity,
                                                       "SimulationTimeCondition", vpath,
                                                       "greaterOrEqual");
                        ParseComparisonRule(rstr, cond.rule, scope_entity,
                                            "SimulationTimeCondition", vpath);
                        grp.conditions.push_back(std::move(cond));
                    } else if (vc.tag == "StoryboardElementStateCondition") {
                        cond.kind = ConditionKind::kStoryboardElementState;
                        cond.storyboard_element_type = ResolveAttr(
                            vc, "storyboardElementType", params, scope_entity,
                            "StoryboardElementStateCondition", vpath);
                        cond.storyboard_element_ref = ResolveAttr(
                            vc, "storyboardElementRef", params, scope_entity,
                            "StoryboardElementStateCondition", vpath);
                        if (cond.storyboard_element_ref.empty()) {
                            AddDiag(scope_entity, "StoryboardElementStateCondition",
                                    "Missing storyboardElementRef attribute", vpath);
                        }
                        std::string st = ResolveAttr(vc, "state", params, scope_entity,
                                                     "StoryboardElementStateCondition", vpath);
                        ParseStoryboardStateAttr(st, cond.expected_state, scope_entity,
                                                 "StoryboardElementStateCondition", vpath);
                        grp.conditions.push_back(std::move(cond));
                    } else {
                        AddDiag(scope_entity, vc.tag,
                                "Unsupported ByValueCondition '" + vc.tag +
                                    "': only SimulationTimeCondition and "
                                    "StoryboardElementStateCondition are supported",
                                vpath);
                    }
                } else if (const XmlNode* by_ent = cnode.FindChild("ByEntityCondition")) {
                    std::string ent_for_diag = scope_entity;
                    if (const XmlNode* te = by_ent->FindChild("TriggeringEntities")) {
                        cond.triggering_entities_rule = ResolveAttr(
                            *te, "triggeringEntitiesRule", params, scope_entity,
                            "TriggeringEntities", cpath + "/ByEntityCondition/TriggeringEntities",
                            "any");
                        for (const XmlNode* er : te->FindChildren("EntityRef")) {
                            std::string ref = ResolveAttr(
                                *er, "entityRef", params, scope_entity, "EntityRef",
                                cpath + "/ByEntityCondition/TriggeringEntities/EntityRef");
                            ValidateEntityRef(
                                ref, "TriggeringEntities",
                                cpath + "/ByEntityCondition/TriggeringEntities/EntityRef");
                            cond.triggering_entities.push_back(ref);
                        }
                        if (!cond.triggering_entities.empty()) {
                            ent_for_diag = cond.triggering_entities.front();
                        }
                    } else {
                        AddDiag(scope_entity, "ByEntityCondition",
                                "ByEntityCondition missing <TriggeringEntities>", cpath);
                    }

                    const XmlNode* ec_wrap = by_ent->FindChild("EntityCondition");
                    if (!ec_wrap || ec_wrap->children.empty()) {
                        AddDiag(ent_for_diag, "EntityCondition",
                                "ByEntityCondition missing child <EntityCondition>", cpath);
                        continue;
                    }
                    const XmlNode& ec = ec_wrap->children.front();
                    std::string epath = cpath + "/ByEntityCondition/EntityCondition/" + ec.tag;

                    if (ec.tag == "SpeedCondition") {
                        cond.kind = ConditionKind::kSpeed;
                        cond.threshold = ResolveDoubleAttr(ec, "value", params, ent_for_diag,
                                                           "SpeedCondition", epath, true, 0.0);
                        std::string rstr = ResolveAttr(ec, "rule", params, ent_for_diag,
                                                       "SpeedCondition", epath, "greaterOrEqual");
                        ParseComparisonRule(rstr, cond.rule, ent_for_diag, "SpeedCondition", epath);
                        grp.conditions.push_back(std::move(cond));
                    } else if (ec.tag == "RelativeDistanceCondition") {
                        cond.kind = ConditionKind::kRelativeDistance;
                        cond.target_entity_ref = ResolveAttr(ec, "entityRef", params, ent_for_diag,
                                                             "RelativeDistanceCondition", epath);
                        ValidateEntityRef(cond.target_entity_ref, "RelativeDistanceCondition",
                                          epath);
                        cond.threshold = ResolveDoubleAttr(ec, "value", params, ent_for_diag,
                                                           "RelativeDistanceCondition", epath, true,
                                                           0.0);
                        std::string rstr =
                            ResolveAttr(ec, "rule", params, ent_for_diag,
                                        "RelativeDistanceCondition", epath, "lessThan");
                        ParseComparisonRule(rstr, cond.rule, ent_for_diag,
                                            "RelativeDistanceCondition", epath);
                        std::string dtype = ToLower(ResolveAttr(
                            ec, "relativeDistanceType", params, ent_for_diag,
                            "RelativeDistanceCondition", epath, "euclideanDistance"));
                        if (dtype == "euclideandistance" || dtype == "cartesiandistance" ||
                            dtype == "euclidean") {
                            cond.distance_type = RelativeDistanceType::kEuclidean;
                        } else if (dtype == "longitudinal") {
                            cond.distance_type = RelativeDistanceType::kLongitudinal;
                        } else if (dtype == "lateral") {
                            cond.distance_type = RelativeDistanceType::kLateral;
                        } else {
                            AddDiag(ent_for_diag, "RelativeDistanceCondition",
                                    "Unsupported relativeDistanceType '" + dtype + "'", epath);
                        }
                        if (ec.HasAttr("freespace")) {
                            std::string fs = ResolveAttr(ec, "freespace", params, ent_for_diag,
                                                         "RelativeDistanceCondition", epath);
                            TryParseBool(fs, cond.freespace);
                        }
                        grp.conditions.push_back(std::move(cond));
                    } else if (ec.tag == "TimeToCollisionCondition") {
                        cond.kind = ConditionKind::kTimeToCollision;
                        cond.threshold = ResolveDoubleAttr(ec, "value", params, ent_for_diag,
                                                           "TimeToCollisionCondition", epath, true,
                                                           0.0);
                        std::string rstr =
                            ResolveAttr(ec, "rule", params, ent_for_diag,
                                        "TimeToCollisionCondition", epath, "lessThan");
                        ParseComparisonRule(rstr, cond.rule, ent_for_diag,
                                            "TimeToCollisionCondition", epath);
                        if (ec.HasAttr("freespace")) {
                            std::string fs = ResolveAttr(ec, "freespace", params, ent_for_diag,
                                                         "TimeToCollisionCondition", epath);
                            TryParseBool(fs, cond.freespace);
                        }
                        const XmlNode* tgt = ec.FindChild("TimeToCollisionConditionTarget");
                        if (!tgt || tgt->children.empty()) {
                            AddDiag(ent_for_diag, "TimeToCollisionCondition",
                                    "Missing <TimeToCollisionConditionTarget>", epath);
                        } else if (const XmlNode* er = tgt->FindChild("EntityRef")) {
                            cond.target_entity_ref = ResolveAttr(
                                *er, "entityRef", params, ent_for_diag, "TimeToCollisionCondition",
                                epath + "/TimeToCollisionConditionTarget/EntityRef");
                            ValidateEntityRef(cond.target_entity_ref, "TimeToCollisionCondition",
                                              epath + "/TimeToCollisionConditionTarget/EntityRef");
                        } else {
                            AddDiag(ent_for_diag, "TimeToCollisionCondition",
                                    "Unsupported TimeToCollisionConditionTarget '" +
                                        tgt->children.front().tag +
                                        "': only <EntityRef> target is supported",
                                    epath + "/TimeToCollisionConditionTarget");
                        }
                        grp.conditions.push_back(std::move(cond));
                    } else if (ec.tag == "CollisionCondition") {
                        cond.kind = ConditionKind::kCollision;
                        if (const XmlNode* er = ec.FindChild("EntityRef")) {
                            cond.target_entity_ref = ResolveAttr(
                                *er, "entityRef", params, ent_for_diag, "CollisionCondition",
                                epath + "/EntityRef");
                            ValidateEntityRef(cond.target_entity_ref, "CollisionCondition",
                                              epath + "/EntityRef");
                        } else if (const XmlNode* bt = ec.FindChild("ByType")) {
                            cond.collision_by_type = ResolveAttr(
                                *bt, "type", params, ent_for_diag, "CollisionCondition",
                                epath + "/ByType");
                        }
                        if (ec.HasAttr("checkInterval")) {
                            std::string ci = ResolveAttr(ec, "checkInterval", params, ent_for_diag,
                                                         "CollisionCondition", epath);
                            TryParseBool(ci, cond.collision_check_interval);
                        }
                        grp.conditions.push_back(std::move(cond));
                    } else {
                        AddDiag(ent_for_diag, ec.tag,
                                "Unsupported EntityCondition '" + ec.tag +
                                    "': supported EntityConditions are SpeedCondition, "
                                    "RelativeDistanceCondition, TimeToCollisionCondition, and "
                                    "CollisionCondition",
                                epath);
                    }
                } else {
                    std::string bad_tag = cnode.children.empty() ? "<empty>"
                                                                 : cnode.children.front().tag;
                    AddDiag(scope_entity, bad_tag,
                            "Condition must contain <ByValueCondition> or <ByEntityCondition>, "
                            "got '" +
                                bad_tag + "'",
                            cpath);
                }
            }
            if (!grp.conditions.empty()) {
                trig.condition_groups.push_back(std::move(grp));
            }
        }
        return trig;
    }

    void ParseStoryboard(const XmlNode& sb, const ParamMap& params) {
        // 1. Init
        if (const XmlNode* init = sb.FindChild("Init")) {
            if (const XmlNode* actions = init->FindChild("Actions")) {
                for (const XmlNode& child : actions->children) {
                    if (child.tag == "Private") {
                        std::string eref =
                            ResolveAttr(child, "entityRef", params, "Init", "Private",
                                        "OpenSCENARIO/Storyboard/Init/Actions/Private");
                        ValidateEntityRef(eref, "Init/Private",
                                          "OpenSCENARIO/Storyboard/Init/Actions/Private");
                        for (const XmlNode& pa : child.children) {
                            if (pa.tag != "PrivateAction") {
                                AddDiag(eref, pa.tag,
                                        "Unexpected element <" + pa.tag + "> inside <Init/Private>",
                                        "OpenSCENARIO/Storyboard/Init/Actions/Private/" + pa.tag);
                                continue;
                            }
                            XoscAction act;
                            if (ParsePrivateAction(
                                    pa, params, eref, "init_" + eref,
                                    "OpenSCENARIO/Storyboard/Init/Actions/Private[@entityRef='" +
                                        eref + "']/PrivateAction",
                                    act)) {
                                result_.scenario.storyboard.init_actions.push_back(std::move(act));
                            }
                        }
                    } else if (child.tag == "GlobalAction") {
                        std::string gtag = child.children.empty() ? "GlobalAction"
                                                                  : child.children.front().tag;
                        AddDiag("Global", gtag,
                                "Unsupported GlobalAction '" + gtag + "' in <Init/Actions>",
                                "OpenSCENARIO/Storyboard/Init/Actions/GlobalAction/" + gtag);
                    } else if (child.tag == "UserDefinedAction") {
                        AddDiag("Global", "UserDefinedAction",
                                "Unsupported UserDefinedAction in <Init/Actions>",
                                "OpenSCENARIO/Storyboard/Init/Actions/UserDefinedAction");
                    } else {
                        AddDiag("Init", child.tag,
                                "Unsupported element <" + child.tag + "> in <Init/Actions>",
                                "OpenSCENARIO/Storyboard/Init/Actions/" + child.tag);
                    }
                }
            }
        }

        // 2. Stories
        for (const XmlNode* story_node : sb.FindChildren("Story")) {
            XoscStory story;
            story.name = ResolveAttr(*story_node, "name", params, "Storyboard", "Story",
                                     "OpenSCENARIO/Storyboard/Story", "Story");
            ParamMap story_params = params;
            if (const XmlNode* spd = story_node->FindChild("ParameterDeclarations")) {
                ParseParameterDeclarations(*spd, story_params, false);
            }

            std::string spath = "OpenSCENARIO/Storyboard/Story[@name='" + story.name + "']";
            for (const XmlNode* act_node : story_node->FindChildren("Act")) {
                XoscAct act;
                act.name = ResolveAttr(*act_node, "name", story_params, story.name, "Act",
                                       spath + "/Act", "Act");
                std::string apath = spath + "/Act[@name='" + act.name + "']";

                for (const XmlNode* mg_node : act_node->FindChildren("ManeuverGroup")) {
                    XoscManeuverGroup mg;
                    mg.name = ResolveAttr(*mg_node, "name", story_params, act.name, "ManeuverGroup",
                                          apath + "/ManeuverGroup", "ManeuverGroup");
                    mg.maximum_execution_count = static_cast<uint32_t>(std::max<int64_t>(
                        1, ResolveInt64Attr(*mg_node, "maximumExecutionCount", story_params,
                                            mg.name, "ManeuverGroup", apath + "/ManeuverGroup",
                                            false, 1)));
                    std::string mgpath = apath + "/ManeuverGroup[@name='" + mg.name + "']";

                    if (const XmlNode* actors_node = mg_node->FindChild("Actors")) {
                        if (actors_node->HasAttr("selectTriggeringEntities")) {
                            std::string ste = ResolveAttr(*actors_node, "selectTriggeringEntities",
                                                          story_params, mg.name, "Actors",
                                                          mgpath + "/Actors");
                            TryParseBool(ste, mg.select_triggering_entities);
                        }
                        for (const XmlNode* er : actors_node->FindChildren("EntityRef")) {
                            std::string aref = ResolveAttr(*er, "entityRef", story_params, mg.name,
                                                           "EntityRef",
                                                           mgpath + "/Actors/EntityRef");
                            ValidateEntityRef(aref, "ManeuverGroup/Actors",
                                              mgpath + "/Actors/EntityRef");
                            mg.actors.push_back(aref);
                        }
                    }

                    std::string primary_actor = mg.actors.empty() ? mg.name : mg.actors.front();

                    for (const XmlNode* man_node : mg_node->FindChildren("Maneuver")) {
                        XoscManeuver man;
                        man.name = ResolveAttr(*man_node, "name", story_params, primary_actor,
                                               "Maneuver", mgpath + "/Maneuver", "Maneuver");
                        ParamMap man_params = story_params;
                        if (const XmlNode* mpd = man_node->FindChild("ParameterDeclarations")) {
                            ParseParameterDeclarations(*mpd, man_params, false);
                        }
                        std::string manpath = mgpath + "/Maneuver[@name='" + man.name + "']";

                        for (const XmlNode* ev_node : man_node->FindChildren("Event")) {
                            XoscEvent ev;
                            ev.name = ResolveAttr(*ev_node, "name", man_params, primary_actor,
                                                  "Event", manpath + "/Event", "Event");
                            ev.priority = ResolveAttr(*ev_node, "priority", man_params,
                                                      primary_actor, ev.name, manpath + "/Event",
                                                      "overwrite");
                            ev.maximum_execution_count = static_cast<uint32_t>(std::max<int64_t>(
                                1, ResolveInt64Attr(*ev_node, "maximumExecutionCount", man_params,
                                                    primary_actor, ev.name, manpath + "/Event",
                                                    false, 1)));
                            std::string evpath = manpath + "/Event[@name='" + ev.name + "']";

                            for (const XmlNode* act_el : ev_node->FindChildren("Action")) {
                                std::string aname = ResolveAttr(*act_el, "name", man_params,
                                                                primary_actor, "Action",
                                                                evpath + "/Action", ev.name);
                                std::string actpath = evpath + "/Action[@name='" + aname + "']";
                                if (act_el->children.empty()) {
                                    AddDiag(primary_actor, aname, "<Action> has no child element",
                                            actpath);
                                    continue;
                                }
                                const XmlNode& sub = act_el->children.front();
                                if (sub.tag == "PrivateAction") {
                                    XoscAction parsed;
                                    if (ParsePrivateAction(sub, man_params, primary_actor, aname,
                                                           actpath + "/PrivateAction", parsed)) {
                                        ev.actions.push_back(std::move(parsed));
                                    }
                                } else if (sub.tag == "GlobalAction") {
                                    std::string gtag = sub.children.empty()
                                                           ? "GlobalAction"
                                                           : sub.children.front().tag;
                                    AddDiag(primary_actor, gtag,
                                            "Unsupported GlobalAction '" + gtag + "' in Event '" +
                                                ev.name + "'",
                                            actpath + "/GlobalAction/" + gtag);
                                } else if (sub.tag == "UserDefinedAction") {
                                    AddDiag(primary_actor, "UserDefinedAction",
                                            "Unsupported UserDefinedAction in Event '" + ev.name +
                                                "'",
                                            actpath + "/UserDefinedAction");
                                } else {
                                    AddDiag(primary_actor, sub.tag,
                                            "Unsupported Action element '" + sub.tag +
                                                "' in Event '" + ev.name + "'",
                                            actpath + "/" + sub.tag);
                                }
                            }

                            if (const XmlNode* st = ev_node->FindChild("StartTrigger")) {
                                ev.start_trigger = ParseTrigger(*st, man_params, primary_actor,
                                                                evpath + "/StartTrigger");
                            }
                            man.events.push_back(std::move(ev));
                        }
                        mg.maneuvers.push_back(std::move(man));
                    }

                    if (mg_node->FindChild("CatalogReference")) {
                        AddDiag(primary_actor, "CatalogReference",
                                "CatalogReference in ManeuverGroup is not supported",
                                mgpath + "/CatalogReference");
                    }

                    act.maneuver_groups.push_back(std::move(mg));
                }

                if (const XmlNode* ast = act_node->FindChild("StartTrigger")) {
                    act.start_trigger =
                        ParseTrigger(*ast, story_params, act.name, apath + "/StartTrigger");
                }
                if (const XmlNode* astop = act_node->FindChild("StopTrigger")) {
                    act.stop_trigger =
                        ParseTrigger(*astop, story_params, act.name, apath + "/StopTrigger");
                }
                story.acts.push_back(std::move(act));
            }

            result_.scenario.storyboard.stories.push_back(std::move(story));
        }

        // 3. Storyboard StopTrigger
        if (const XmlNode* stop_trig = sb.FindChild("StopTrigger")) {
            result_.scenario.storyboard.stop_trigger =
                ParseTrigger(*stop_trig, params, "Storyboard", "OpenSCENARIO/Storyboard/StopTrigger");
        }
    }

    const ParamMap& overrides_;
    XoscParseResult& result_;
    std::set<std::string> declared_entities_;
};

// ---------------------------------------------------------------------------
// Road / Lane Resolution Helpers
// ---------------------------------------------------------------------------

constexpr double kDefaultLaneWidthM = 3.5;

double DefaultLaneCenterT(int32_t lane_id) {
    if (lane_id < 0) {
        return (static_cast<double>(lane_id) + 0.5) * kDefaultLaneWidthM;
    }
    if (lane_id > 0) {
        return (static_cast<double>(lane_id) - 0.5) * kDefaultLaneWidthM;
    }
    return 0.0;
}

int32_t StepLaneId(int32_t base_lane_id, int32_t delta) {
    int32_t cur = base_lane_id;
    int32_t step = (delta >= 0) ? 1 : -1;
    int32_t count = std::abs(delta);
    for (int32_t i = 0; i < count; ++i) {
        cur += step;
        if (cur == 0) cur += step;  // Skip center line lane 0.
    }
    return cur;
}

double LaneCenterOffsetT(int64_t road_id, int32_t lane_id, double s, const RoadNetwork* road) {
    if (road) {
        const RoadDefinition* rdef = road->Geometry().FindRoad(road_id);
        if (rdef) {
            int32_t sec_idx = road->Geometry().FindLaneSectionIndex(*rdef, s);
            auto bounds = road->Geometry().LaneLateralBounds(*rdef, sec_idx, lane_id, s);
            if (bounds) {
                return 0.5 * (bounds->first + bounds->second);
            }
        }
    }
    return DefaultLaneCenterT(lane_id);
}

bool IsImmediateActStartTrigger(const XoscTrigger& trig) {
    if (trig.Empty()) return true;
    for (const auto& grp : trig.condition_groups) {
        if (grp.conditions.size() == 1) {
            const auto& c = grp.conditions.front();
            if (c.kind == ConditionKind::kSimulationTime && c.delay_s <= 1e-9 &&
                c.threshold <= 1e-9 &&
                (c.rule == ComparisonRule::kGreaterOrEqual ||
                 c.rule == ComparisonRule::kEqualTo)) {
                return true;
            }
        }
    }
    return false;
}

}  // namespace

// ---------------------------------------------------------------------------
// XoscDiagnostic & XoscScenario Helpers
// ---------------------------------------------------------------------------

std::string XoscDiagnostic::Format() const {
    std::ostringstream oss;
    oss << "[XOSC " << SimErrorCodeToString(code) << "] entity='" << entity
        << "' element='" << action_or_condition << "'";
    if (!xml_path.empty()) {
        oss << " path='" << xml_path << "'";
    }
    oss << ": " << reason;
    return oss.str();
}

const XoscEntity* XoscScenario::FindEntity(const std::string& name) const {
    for (const auto& e : entities) {
        if (e.name == name) return &e;
    }
    return nullptr;
}

std::optional<std::string> XoscScenario::FindParameterValue(const std::string& name) const {
    auto it = parameters.find(name);
    if (it == parameters.end()) return std::nullopt;
    return it->second.value;
}

// ---------------------------------------------------------------------------
// Public Parsing API
// ---------------------------------------------------------------------------

XoscParseResult ParseXoscString(const std::string& xml_content,
                                const std::map<std::string, std::string>& parameter_overrides) {
    XoscParseResult result;
    XmlNode root;
    std::string xml_err;
    XoscXmlParser xml_parser(xml_content);
    if (!xml_parser.Parse(root, &xml_err)) {
        result.diagnostics.push_back(XoscDiagnostic{
            SimErrorCode::kInvalidArgument,
            "OpenSCENARIO",
            "XML",
            "XML parse error: " + xml_err,
            "/",
        });
        result.ok = false;
        return result;
    }

    XoscSemanticParser sem(parameter_overrides, result);
    sem.ParseRoot(root);
    result.ok = result.diagnostics.empty();
    return result;
}

XoscParseResult ParseXoscFile(const std::string& file_path,
                              const std::map<std::string, std::string>& parameter_overrides) {
    std::ifstream ifs(file_path);
    if (!ifs.is_open()) {
        XoscParseResult result;
        result.ok = false;
        result.diagnostics.push_back(XoscDiagnostic{
            SimErrorCode::kNotFound,
            "OpenSCENARIO",
            "File",
            "Failed to open OpenSCENARIO file: " + file_path,
            file_path,
        });
        return result;
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return ParseXoscString(oss.str(), parameter_overrides);
}

// ---------------------------------------------------------------------------
// Position Resolution (ENU)
// ---------------------------------------------------------------------------

Transform3f ResolveXoscPosition(const XoscPosition& pos, const RoadNetwork* road) {
    if (pos.kind == XoscPositionKind::kWorld) {
        Transform3f tf;
        tf.translation = {
            static_cast<float>(pos.x),
            static_cast<float>(pos.y),
            static_cast<float>(pos.z),
        };
        tf.rotation = Quatf::FromEulerZYX(static_cast<float>(pos.r),
                                          static_cast<float>(pos.p),
                                          static_cast<float>(pos.h));
        return tf;
    }

    if (pos.kind == XoscPositionKind::kLane) {
        double travel_yaw = (pos.lane_id > 0) ? kPiD : 0.0;
        double pitch = 0.0;
        double roll = 0.0;
        Vec3f translation{
            static_cast<float>(pos.s),
            static_cast<float>(DefaultLaneCenterT(pos.lane_id) + pos.offset),
            0.0f,
        };

        if (road) {
            double t_center = LaneCenterOffsetT(pos.road_id, pos.lane_id, pos.s, road);
            RoadPose rp = road->Geometry().EvaluatePose(pos.road_id, pos.s, t_center + pos.offset);
            if (rp.valid) {
                translation = {
                    static_cast<float>(rp.position_enu.x),
                    static_cast<float>(rp.position_enu.y),
                    static_cast<float>(rp.position_enu.z),
                };
                travel_yaw = rp.yaw_rad + ((pos.lane_id > 0) ? kPiD : 0.0);
                pitch = rp.pitch_rad;
                roll = rp.roll_rad;
            }
        }

        double final_yaw = travel_yaw;
        double final_pitch = pitch;
        double final_roll = roll;
        if (pos.orientation.specified) {
            if (pos.orientation.is_relative) {
                final_yaw += pos.orientation.h;
                final_pitch += pos.orientation.p;
                final_roll += pos.orientation.r;
            } else {
                final_yaw = pos.orientation.h;
                final_pitch = pos.orientation.p;
                final_roll = pos.orientation.r;
            }
        }

        Transform3f tf;
        tf.translation = translation;
        tf.rotation = Quatf::FromEulerZYX(static_cast<float>(final_roll),
                                          static_cast<float>(final_pitch),
                                          static_cast<float>(final_yaw));
        return tf;
    }

    // RoadPosition
    double yaw = 0.0;
    double pitch = 0.0;
    double roll = 0.0;
    Vec3f translation{static_cast<float>(pos.s), static_cast<float>(pos.offset), 0.0f};
    if (road) {
        RoadPose rp = road->Geometry().EvaluatePose(pos.road_id, pos.s, pos.offset);
        if (rp.valid) {
            translation = {
                static_cast<float>(rp.position_enu.x),
                static_cast<float>(rp.position_enu.y),
                static_cast<float>(rp.position_enu.z),
            };
            yaw = rp.yaw_rad;
            pitch = rp.pitch_rad;
            roll = rp.roll_rad;
        }
    }
    if (pos.orientation.specified) {
        if (pos.orientation.is_relative) {
            yaw += pos.orientation.h;
            pitch += pos.orientation.p;
            roll += pos.orientation.r;
        } else {
            yaw = pos.orientation.h;
            pitch = pos.orientation.p;
            roll = pos.orientation.r;
        }
    }
    Transform3f tf;
    tf.translation = translation;
    tf.rotation = Quatf::FromEulerZYX(static_cast<float>(roll),
                                      static_cast<float>(pitch),
                                      static_cast<float>(yaw));
    return tf;
}

// ---------------------------------------------------------------------------
// LoadIntoScenarioExecutor Bridge
// ---------------------------------------------------------------------------

XoscExecutorLoadResult LoadIntoScenarioExecutor(const XoscScenario& xosc,
                                                ScenarioExecutor& exec,
                                                EcsWorld* world,
                                                RoadNetwork* road) {
    XoscExecutorLoadResult res;

    // 1. Initialize entity runtime bindings from <Entities>.
    for (const auto& ent : xosc.entities) {
        XoscEntityRuntimeBinding b;
        b.name = ent.name;
        b.kind = ent.kind;
        b.is_ego = ent.is_ego;
        res.bindings[ent.name] = b;
    }

    // 2. Apply Init actions (first pass: positions & absolute speeds; second pass: relative speeds).
    for (const auto& init_act : xosc.storyboard.init_actions) {
        auto bit = res.bindings.find(init_act.entity_ref);
        if (bit == res.bindings.end()) {
            res.diagnostics.push_back(XoscDiagnostic{
                SimErrorCode::kInvalidArgument,
                init_act.entity_ref,
                init_act.name,
                "Init action references undeclared entity '" + init_act.entity_ref + "'",
                "Storyboard/Init",
            });
            continue;
        }
        auto& b = bit->second;
        if (init_act.kind == XoscActionKind::kTeleport) {
            b.initial_pose = ResolveXoscPosition(init_act.teleport_position, road);
            if (init_act.teleport_position.kind == XoscPositionKind::kLane) {
                b.has_lane_position = true;
                b.initial_road_id = init_act.teleport_position.road_id;
                b.initial_lane_id = init_act.teleport_position.lane_id;
                b.initial_s = init_act.teleport_position.s;
                b.initial_lane_offset = init_act.teleport_position.offset;
            } else if (road) {
                auto qr = road->QueryPosition(b.initial_pose.translation);
                if (qr.ok && qr.Best()) {
                    b.has_lane_position = true;
                    b.initial_road_id = qr.Best()->road_id;
                    b.initial_lane_id = qr.Best()->lane_id;
                    b.initial_s = qr.Best()->s;
                    b.initial_lane_offset = 0.0;
                }
            }
        } else if (init_act.kind == XoscActionKind::kSpeed && !init_act.is_relative_speed) {
            b.initial_speed_mps = init_act.target_speed_mps;
        }
    }

    // Second pass for relative Init speeds.
    for (const auto& init_act : xosc.storyboard.init_actions) {
        if (init_act.kind == XoscActionKind::kSpeed && init_act.is_relative_speed) {
            auto bit = res.bindings.find(init_act.entity_ref);
            auto rit = res.bindings.find(init_act.speed_ref_entity);
            if (bit != res.bindings.end() && rit != res.bindings.end()) {
                double ref_spd = rit->second.initial_speed_mps;
                if (ToLower(init_act.relative_speed_type) == "factor") {
                    bit->second.initial_speed_mps = ref_spd * init_act.target_speed_mps;
                } else {
                    bit->second.initial_speed_mps = ref_spd + init_act.target_speed_mps;
                }
            }
        }
    }

    // 3. Determine recommended motion model per entity by inspecting Story actions.
    for (const auto& story : xosc.storyboard.stories) {
        for (const auto& act : story.acts) {
            for (const auto& mg : act.maneuver_groups) {
                for (const auto& man : mg.maneuvers) {
                    for (const auto& ev : man.events) {
                        for (const auto& a : ev.actions) {
                            const std::vector<std::string>& targets =
                                mg.actors.empty() ? std::vector<std::string>{a.entity_ref}
                                                  : mg.actors;
                            for (const auto& tname : targets) {
                                auto bit = res.bindings.find(tname);
                                if (bit == res.bindings.end()) continue;
                                if (a.kind == XoscActionKind::kFollowTrajectory) {
                                    bit->second.recommended_model = MotionModelKind::kTrajectory;
                                } else if (a.kind == XoscActionKind::kTeleport &&
                                           bit->second.recommended_model !=
                                               MotionModelKind::kTrajectory) {
                                    bit->second.recommended_model = MotionModelKind::kKinematic;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // 4. Spawn entities in EcsWorld (if provided) or assign deterministic 1-indexed EntityIds.
    if (world) {
        std::vector<std::pair<uint64_t, std::string>> req_to_name;
        for (const auto& ent : xosc.entities) {
            const auto& b = res.bindings[ent.name];
            EntitySpawnSpec spec;

            TransformComponent tc;
            tc.pose = b.initial_pose;
            spec.transform = tc;

            DynamicsComponent dc;
            Vec3f fwd = b.initial_pose.TransformDirection({1.0f, 0.0f, 0.0f});
            dc.velocity = fwd * static_cast<float>(b.initial_speed_mps);
            dc.mass_kg = static_cast<float>(ent.mass_kg);
            dc.is_ego = b.is_ego;
            dc.is_static = (ent.kind == XoscEntityKind::kMiscObject &&
                            std::abs(b.initial_speed_mps) < 1e-6);
            spec.dynamics = dc;

            CollisionComponent cc;
            cc.half_extents = ent.bounding_box.HalfExtents();
            cc.collision_layer = (ent.kind == XoscEntityKind::kPedestrian)
                                     ? CollisionLayer::kPedestrian
                                     : CollisionLayer::kVehicleBody;
            spec.collision = cc;

            ControllerComponent ctrl;
            ctrl.controller_type = b.is_ego ? "ego_scenario" : "npc_scenario";
            ctrl.gear = (b.initial_speed_mps > 0.01) ? GearRequest::kDrive : GearRequest::kPark;
            spec.controller = ctrl;

            SemanticComponent sem;
            sem.name = ent.name;
            sem.role = b.is_ego ? "ego"
                                : (ent.kind == XoscEntityKind::kPedestrian ? "pedestrian" : "npc");
            spec.semantic = sem;

            uint64_t req_id = world->QueueSpawn(spec);
            req_to_name.emplace_back(req_id, ent.name);
        }

        auto commit_rep = world->CommitStructuralChanges(ExecutionPhase::k08_StructuralChanges,
                                                         RationalTime(0, 1));
        if (commit_rep.status != SimErrorCode::kOk) {
            res.diagnostics.push_back(XoscDiagnostic{
                commit_rep.status,
                "EcsWorld",
                "CommitStructuralChanges",
                commit_rep.error,
                "Storyboard/Init",
            });
            res.ok = false;
            return res;
        }
        std::map<uint64_t, EntityId> spawned_map;
        for (const auto& s : commit_rep.spawned) {
            spawned_map[s.request_id] = s.entity;
        }
        for (const auto& rn : req_to_name) {
            EntityId eid = spawned_map[rn.first];
            res.entity_ids[rn.second] = eid;
            res.bindings[rn.second].entity_id = eid;
        }
    } else {
        uint32_t next_id = 1;
        for (const auto& ent : xosc.entities) {
            EntityId eid{next_id++, 1};
            res.entity_ids[ent.name] = eid;
            res.bindings[ent.name].entity_id = eid;
        }
    }

    // 5. Construct ready-to-step motion models for each entity.
    for (const auto& ent : xosc.entities) {
        const auto& b = res.bindings[ent.name];
        RationalTime period = b.is_ego ? RationalTime::FromRateHz(100)
                                       : RationalTime::FromRateHz(40);
        if (b.recommended_model == MotionModelKind::kTrajectory) {
            Vec3f fwd = b.initial_pose.TransformDirection({1.0f, 0.0f, 0.0f});
            Vec3f vel = fwd * static_cast<float>(b.initial_speed_mps);
            std::vector<TrajectoryWaypoint> init_wps{
                TrajectoryWaypoint{RationalTime(0, 1), b.initial_pose, vel},
            };
            res.owned_models[b.entity_id] =
                std::make_unique<TrajectoryMotionModel>(b.entity_id, std::move(init_wps), period);
        } else if (b.recommended_model == MotionModelKind::kKinematic) {
            res.owned_models[b.entity_id] = std::make_unique<KinematicMotionModel>(
                b.entity_id, b.initial_pose, b.initial_speed_mps, period, true);
        } else {
            res.owned_models[b.entity_id] = std::make_unique<ParametricMotionModel>(
                b.entity_id, b.initial_pose, b.initial_speed_mps, period);
        }
    }

    // Helper: Convert XoscCondition -> ScenarioCondition(s).
    auto convert_condition = [&](const XoscCondition& xc,
                                 std::vector<ScenarioCondition>& out_conds) {
        auto make_base = [&](const std::string& entity_name) {
            ScenarioCondition sc;
            sc.name = xc.name;
            sc.kind = xc.kind;
            sc.rule = xc.rule;
            sc.edge = xc.edge;
            sc.delay = SecondsToRational(xc.delay_s);
            sc.threshold = xc.threshold;
            sc.distance_type = xc.distance_type;
            sc.collision_check_interval = xc.collision_check_interval;
            sc.storyboard_element_name = xc.storyboard_element_ref;
            sc.expected_state = xc.expected_state;
            if (!entity_name.empty()) {
                auto it = res.entity_ids.find(entity_name);
                if (it != res.entity_ids.end()) sc.entity = it->second;
            }
            if (!xc.target_entity_ref.empty()) {
                auto it = res.entity_ids.find(xc.target_entity_ref);
                if (it != res.entity_ids.end()) sc.target_entity = it->second;
            }
            return sc;
        };

        if (xc.kind == ConditionKind::kSimulationTime ||
            xc.kind == ConditionKind::kStoryboardElementState) {
            out_conds.push_back(make_base(""));
        } else if (!xc.triggering_entities.empty()) {
            // Note: for single triggering entity (or "all"), add each as AND condition;
            // multi-entity "any" is expanded at ConditionGroup level below.
            out_conds.push_back(make_base(xc.triggering_entities.front()));
        } else {
            out_conds.push_back(make_base(""));
        }
    };

    // Helper: Convert XoscTrigger -> vector<ConditionGroup> (handling multi-entity "any"/"all").
    auto convert_trigger_groups = [&](const XoscTrigger& xt) {
        std::vector<ConditionGroup> groups;
        size_t gidx = 0;
        for (const auto& xg : xt.condition_groups) {
            ConditionGroup base_grp;
            base_grp.name = "group_" + std::to_string(gidx++);

            // Handle multi-entity triggeringEntitiesRule="any" by branching groups.
            std::vector<ConditionGroup> expanded{base_grp};
            for (const auto& xc : xg.conditions) {
                if (xc.triggering_entities.size() > 1 &&
                    ToLower(xc.triggering_entities_rule) == "any") {
                    std::vector<ConditionGroup> next_expanded;
                    for (const auto& cur_g : expanded) {
                        for (const auto& ename : xc.triggering_entities) {
                            ConditionGroup copy = cur_g;
                            XoscCondition single = xc;
                            single.triggering_entities = {ename};
                            convert_condition(single, copy.conditions);
                            next_expanded.push_back(std::move(copy));
                        }
                    }
                    expanded = std::move(next_expanded);
                } else if (xc.triggering_entities.size() > 1 &&
                           ToLower(xc.triggering_entities_rule) == "all") {
                    for (auto& cur_g : expanded) {
                        for (const auto& ename : xc.triggering_entities) {
                            XoscCondition single = xc;
                            single.triggering_entities = {ename};
                            convert_condition(single, cur_g.conditions);
                        }
                    }
                } else {
                    for (auto& cur_g : expanded) {
                        convert_condition(xc, cur_g.conditions);
                    }
                }
            }
            for (auto& g : expanded) {
                if (!g.conditions.empty()) groups.push_back(std::move(g));
            }
        }
        return groups;
    };

    // Helper: Convert XoscAction -> ScenarioAction for a specific actor.
    auto convert_action = [&](const XoscAction& xa, const std::string& actor_name) {
        ScenarioAction sa;
        sa.action_id = xa.name;
        sa.target_entity = res.FindEntityId(actor_name);
        const auto& b = res.bindings[actor_name];

        switch (xa.kind) {
            case XoscActionKind::kSpeed: {
                sa.type = ScenarioActionType::kSpeedAction;
                sa.resolve_speed_at_trigger = true;
                sa.speed_is_relative = xa.is_relative_speed;
                sa.speed_ref_entity =
                    xa.is_relative_speed ? res.FindEntityId(xa.speed_ref_entity) : EntityId{};
                sa.speed_relative_is_factor = (ToLower(xa.relative_speed_type) == "factor");
                sa.raw_speed_target_value = xa.target_speed_mps;
                sa.dynamics_shape = xa.dynamics.dynamics_shape;
                sa.dynamics_dimension = xa.dynamics.dynamics_dimension;
                sa.dynamics_value = xa.dynamics.value;

                // Keep initial-binding estimate as fallback if invoked outside ScenarioExecutor.
                double tgt_spd = xa.target_speed_mps;
                if (xa.is_relative_speed) {
                    auto rit = res.bindings.find(xa.speed_ref_entity);
                    double ref_spd = (rit != res.bindings.end()) ? rit->second.initial_speed_mps : 0.0;
                    tgt_spd = sa.speed_relative_is_factor
                                  ? (ref_spd * xa.target_speed_mps)
                                  : (ref_spd + xa.target_speed_mps);
                }
                sa.target_speed_mps = tgt_spd;

                std::string shape = ToLower(xa.dynamics.dynamics_shape);
                std::string dim = ToLower(xa.dynamics.dynamics_dimension);
                if (shape == "step") {
                    sa.duration_s = 0.0;
                } else if (dim == "time") {
                    sa.duration_s = std::max(0.0, xa.dynamics.value);
                } else if (dim == "rate") {
                    double dv = std::abs(tgt_spd - b.initial_speed_mps);
                    sa.duration_s = (xa.dynamics.value > 1e-6) ? (dv / xa.dynamics.value) : 0.0;
                } else if (dim == "distance") {
                    double avg_v = std::max(0.5, 0.5 * (b.initial_speed_mps + tgt_spd));
                    sa.duration_s = xa.dynamics.value / avg_v;
                }
                break;
            }

            case XoscActionKind::kLaneChange: {
                sa.type = ScenarioActionType::kLaneChangeAction;
                sa.resolve_lane_change_at_trigger = true;
                sa.lane_change_is_relative = xa.is_relative_lane;
                sa.lane_change_ref_entity =
                    xa.is_relative_lane ? res.FindEntityId(xa.lane_ref_entity) : EntityId{};
                sa.target_lane_id = xa.target_lane_id;
                sa.relative_lane_delta = xa.relative_lane_delta;
                sa.target_lane_offset_m = xa.target_lane_offset_m;
                sa.dynamics_shape = xa.dynamics.dynamics_shape;
                sa.dynamics_dimension = xa.dynamics.dynamics_dimension;
                sa.dynamics_value = xa.dynamics.value;

                // Keep initial-binding estimate as fallback when ctx.road is not provided.
                int32_t target_lane = xa.target_lane_id;
                if (xa.is_relative_lane) {
                    auto rit = res.bindings.find(xa.lane_ref_entity);
                    int32_t ref_lane = (rit != res.bindings.end()) ? rit->second.initial_lane_id
                                                                   : b.initial_lane_id;
                    target_lane = StepLaneId(ref_lane, xa.relative_lane_delta);
                }

                double t_from =
                    LaneCenterOffsetT(b.initial_road_id, b.initial_lane_id, b.initial_s, road) +
                    b.initial_lane_offset;
                double t_to =
                    LaneCenterOffsetT(b.initial_road_id, target_lane, b.initial_s, road) +
                    xa.target_lane_offset_m;
                double delta_t = t_to - t_from;
                // In vehicle frame: +Y is left. For lane_id < 0 driving +s, +t is left (+delta_t).
                // For lane_id > 0 driving -s, -t is left (-delta_t).
                sa.target_lateral_offset_m = (b.initial_lane_id > 0) ? -delta_t : delta_t;

                std::string shape = ToLower(xa.dynamics.dynamics_shape);
                std::string dim = ToLower(xa.dynamics.dynamics_dimension);
                if (shape == "step") {
                    sa.duration_s = 0.05;
                } else if (dim == "time") {
                    sa.duration_s = std::max(0.05, xa.dynamics.value);
                } else if (dim == "distance") {
                    double spd = std::max(0.5, b.initial_speed_mps);
                    sa.duration_s = std::max(0.05, xa.dynamics.value / spd);
                } else if (dim == "rate") {
                    double rate = std::max(0.1, xa.dynamics.value);
                    sa.duration_s = std::max(0.05, std::abs(sa.target_lateral_offset_m) / rate);
                }
                break;
            }

            case XoscActionKind::kLaneOffset: {
                sa.type = ScenarioActionType::kLaneOffsetAction;
                sa.resolve_lane_offset_at_trigger = true;
                sa.lane_offset_is_relative = xa.is_relative_lane_offset;
                sa.lane_offset_ref_entity =
                    xa.is_relative_lane_offset ? res.FindEntityId(xa.lane_offset_ref_entity)
                                               : EntityId{};
                sa.raw_lane_offset_value = xa.lane_offset_m;
                sa.max_lateral_acc = xa.max_lateral_acc;

                double delta_t = xa.lane_offset_m - b.initial_lane_offset;
                if (xa.is_relative_lane_offset) {
                    auto rit = res.bindings.find(xa.lane_offset_ref_entity);
                    double ref_off =
                        (rit != res.bindings.end()) ? rit->second.initial_lane_offset : 0.0;
                    delta_t = (ref_off + xa.lane_offset_m) - b.initial_lane_offset;
                }
                sa.target_lateral_offset_m = (b.initial_lane_id > 0) ? -delta_t : delta_t;
                double acc = std::max(0.2, xa.max_lateral_acc);
                sa.duration_s = std::max(0.05, std::sqrt(4.0 * std::abs(delta_t) / acc));
                break;
            }

            case XoscActionKind::kTeleport: {
                sa.type = ScenarioActionType::kTeleportAction;
                sa.teleport_pose = ResolveXoscPosition(xa.teleport_position, road);
                break;
            }

            case XoscActionKind::kFollowTrajectory: {
                sa.type = ScenarioActionType::kFollowTrajectoryAction;
                sa.trajectory_timing_relative = xa.timing_relative;
                std::vector<TrajectoryWaypoint> wps;
                wps.reserve(xa.trajectory_vertices.size());
                for (const auto& vtx : xa.trajectory_vertices) {
                    TrajectoryWaypoint wp;
                    double t_s = vtx.time_s * xa.timing_scale + xa.timing_offset_s;
                    wp.time = SecondsToRational(t_s);
                    wp.pose = ResolveXoscPosition(vtx.position, road);
                    wps.push_back(wp);
                }
                // Compute finite-difference tangent velocities for smooth Hermite interpolation.
                for (size_t i = 0; i < wps.size(); ++i) {
                    if (wps.size() == 1) {
                        Vec3f fwd = wps[0].pose.TransformDirection({1.0f, 0.0f, 0.0f});
                        wps[0].velocity = fwd * static_cast<float>(b.initial_speed_mps);
                    } else if (i == 0) {
                        double dt = (wps[1].time - wps[0].time).ToSecondsDouble();
                        if (dt > 1e-6) {
                            wps[i].velocity = (wps[1].pose.translation - wps[0].pose.translation) /
                                              static_cast<float>(dt);
                        }
                    } else if (i + 1 == wps.size()) {
                        double dt = (wps[i].time - wps[i - 1].time).ToSecondsDouble();
                        if (dt > 1e-6) {
                            wps[i].velocity =
                                (wps[i].pose.translation - wps[i - 1].pose.translation) /
                                static_cast<float>(dt);
                        }
                    } else {
                        double dt = (wps[i + 1].time - wps[i - 1].time).ToSecondsDouble();
                        if (dt > 1e-6) {
                            wps[i].velocity =
                                (wps[i + 1].pose.translation - wps[i - 1].pose.translation) /
                                static_cast<float>(dt);
                        }
                    }
                }
                sa.waypoints = std::move(wps);
                break;
            }
        }
        return sa;
    };

    // 6. Initialize Storyboard element states & register triggers in ScenarioExecutor.
    exec.SetStoryboardElementState("Storyboard", StoryboardElementState::kRunning);

    for (const auto& story : xosc.storyboard.stories) {
        exec.SetStoryboardElementState(story.name, StoryboardElementState::kRunning);

        for (const auto& act : story.acts) {
            bool act_immediate = IsImmediateActStartTrigger(act.start_trigger);
            exec.SetStoryboardElementState(act.name, act_immediate
                                                         ? StoryboardElementState::kRunning
                                                         : StoryboardElementState::kStandby);

            if (!act_immediate) {
                ScenarioTrigger act_start;
                act_start.name = act.name + "::StartTrigger";
                act_start.single_shot = true;
                act_start.groups = convert_trigger_groups(act.start_trigger);
                ScenarioAction set_run;
                set_run.action_id = act.name + "_start";
                set_run.type = ScenarioActionType::kSetStoryboardState;
                set_run.target_element_name = act.name;
                set_run.target_element_state = "running";
                act_start.actions.push_back(std::move(set_run));
                res.registered_trigger_names.push_back(act_start.name);
                exec.AddTrigger(std::move(act_start));
            }

            for (const auto& mg : act.maneuver_groups) {
                for (const auto& man : mg.maneuvers) {
                    for (const auto& ev : man.events) {
                        exec.SetStoryboardElementState(ev.name, StoryboardElementState::kStandby);

                        ScenarioTrigger ev_trig;
                        ev_trig.name = ev.name;
                        ev_trig.single_shot =
                            (ev.maximum_execution_count <= 1 && mg.maximum_execution_count <= 1);
                        ev_trig.groups = convert_trigger_groups(ev.start_trigger);

                        // If Event has no explicit StartTrigger, trigger immediately when active.
                        if (ev_trig.groups.empty()) {
                            ConditionGroup imm;
                            imm.name = "immediate";
                            ScenarioCondition c;
                            c.name = "immediate_time_ge_0";
                            c.kind = ConditionKind::kSimulationTime;
                            c.rule = ComparisonRule::kGreaterOrEqual;
                            c.edge = ConditionEdge::kNone;
                            c.threshold = 0.0;
                            imm.conditions.push_back(std::move(c));
                            ev_trig.groups.push_back(std::move(imm));
                        }

                        // Gate child event on non-immediate Act being running.
                        if (!act_immediate) {
                            ScenarioCondition act_running;
                            act_running.name = act.name + "_is_running";
                            act_running.kind = ConditionKind::kStoryboardElementState;
                            act_running.edge = ConditionEdge::kNone;
                            act_running.storyboard_element_name = act.name;
                            act_running.expected_state = StoryboardElementState::kRunning;
                            for (auto& g : ev_trig.groups) {
                                g.conditions.push_back(act_running);
                            }
                        }

                        // Convert each action for every target actor in the ManeuverGroup.
                        for (const auto& xa : ev.actions) {
                            const std::vector<std::string>& actors =
                                mg.actors.empty() ? std::vector<std::string>{xa.entity_ref}
                                                  : mg.actors;
                            for (const auto& actor_name : actors) {
                                if (res.bindings.find(actor_name) == res.bindings.end()) continue;
                                ev_trig.actions.push_back(convert_action(xa, actor_name));
                            }
                        }

                        // Track real action duration (Standby -> Running -> Complete)
                        // instead of marking multi-second events complete immediately at fire time.
                        ev_trig.completion_element_name = ev.name;

                        res.registered_trigger_names.push_back(ev_trig.name);
                        exec.AddTrigger(std::move(ev_trig));
                    }
                }
            }

            if (!act.stop_trigger.Empty()) {
                ScenarioTrigger act_stop;
                act_stop.name = act.name + "::StopTrigger";
                act_stop.single_shot = true;
                act_stop.groups = convert_trigger_groups(act.stop_trigger);
                ScenarioAction set_done;
                set_done.action_id = act.name + "_stop";
                set_done.type = ScenarioActionType::kSetStoryboardState;
                set_done.target_element_name = act.name;
                set_done.target_element_state = "complete";
                act_stop.actions.push_back(std::move(set_done));
                res.registered_trigger_names.push_back(act_stop.name);
                exec.AddTrigger(std::move(act_stop));
            }
        }
    }

    // 7. Storyboard StopTrigger
    if (!xosc.storyboard.stop_trigger.Empty()) {
        ScenarioTrigger stop_trig;
        stop_trig.name = "Storyboard::StopTrigger";
        stop_trig.single_shot = true;
        stop_trig.groups = convert_trigger_groups(xosc.storyboard.stop_trigger);

        ScenarioAction mark_stop;
        mark_stop.action_id = "storyboard_stop";
        mark_stop.type = ScenarioActionType::kSetStoryboardState;
        mark_stop.target_element_name = "Storyboard";
        mark_stop.target_element_state = "complete";
        stop_trig.actions.push_back(std::move(mark_stop));

        res.stop_trigger_name = stop_trig.name;
        res.registered_trigger_names.push_back(stop_trig.name);
        exec.AddTrigger(std::move(stop_trig));
    }

    res.ok = res.diagnostics.empty();
    return res;
}

}  // namespace gs

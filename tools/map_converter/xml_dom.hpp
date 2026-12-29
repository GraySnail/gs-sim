#pragma once

#include <cctype>
#include <fstream>
#include <map>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

namespace gs::tools {

struct XmlNode {
    std::string tag;
    std::map<std::string, std::string> attrs;
    std::string text;
    std::vector<XmlNode> children;
    int line = 1;

    bool HasAttr(const std::string& key) const {
        return attrs.find(key) != attrs.end();
    }

    std::string Attr(const std::string& key, const std::string& def = "") const {
        auto it = attrs.find(key);
        return it == attrs.end() ? def : it->second;
    }

    double AttrDouble(const std::string& key, double def = 0.0) const {
        auto it = attrs.find(key);
        if (it == attrs.end() || it->second.empty()) return def;
        try {
            return std::stod(it->second);
        } catch (...) {
            return def;
        }
    }

    int64_t AttrInt64(const std::string& key, int64_t def = 0) const {
        auto it = attrs.find(key);
        if (it == attrs.end() || it->second.empty()) return def;
        try {
            return std::stoll(it->second);
        } catch (...) {
            return def;
        }
    }

    int32_t AttrInt32(const std::string& key, int32_t def = 0) const {
        return static_cast<int32_t>(AttrInt64(key, def));
    }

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

class XmlParser {
public:
    static std::optional<XmlNode> ParseString(const std::string& xml,
                                              std::string* error_out = nullptr) {
        XmlParser p(xml);
        auto root = p.ParseDocument();
        if (!root && error_out) {
            *error_out = p.error_;
        }
        return root;
    }

    static std::optional<XmlNode> ParseFile(const std::string& path,
                                            std::string* error_out = nullptr) {
        std::ifstream ifs(path);
        if (!ifs.is_open()) {
            if (error_out) *error_out = "Unable to open XML file: " + path;
            return std::nullopt;
        }
        std::ostringstream oss;
        oss << ifs.rdbuf();
        return ParseString(oss.str(), error_out);
    }

private:
    explicit XmlParser(const std::string& src) : src_(src) {}

    char Peek(size_t offset = 0) const {
        return (pos_ + offset < src_.size()) ? src_[pos_ + offset] : '\0';
    }

    char Get() {
        if (pos_ >= src_.size()) return '\0';
        char c = src_[pos_++];
        if (c == '\n') ++line_;
        return c;
    }

    bool StartsWith(const char* s) const {
        size_t i = 0;
        while (s[i] != '\0') {
            if (pos_ + i >= src_.size() || src_[pos_ + i] != s[i]) return false;
            ++i;
        }
        return true;
    }

    void SkipWs() {
        while (pos_ < src_.size() && std::isspace(static_cast<unsigned char>(src_[pos_]))) {
            Get();
        }
    }

    bool SkipMisc() {
        while (pos_ < src_.size()) {
            SkipWs();
            if (StartsWith("<!--")) {
                pos_ += 4;
                while (pos_ < src_.size() && !StartsWith("-->")) Get();
                if (!StartsWith("-->")) {
                    error_ = "Unterminated XML comment at line " + std::to_string(line_);
                    return false;
                }
                pos_ += 3;
            } else if (StartsWith("<?")) {
                pos_ += 2;
                while (pos_ < src_.size() && !StartsWith("?>")) Get();
                if (!StartsWith("?>")) {
                    error_ = "Unterminated XML processing instruction at line " + std::to_string(line_);
                    return false;
                }
                pos_ += 2;
            } else if (StartsWith("<!DOCTYPE")) {
                pos_ += 9;
                while (pos_ < src_.size() && Peek() != '>') Get();
                if (Peek() == '>') Get();
            } else {
                break;
            }
        }
        return true;
    }

    static std::string UnescapeEntities(const std::string& in) {
        std::string out;
        out.reserve(in.size());
        for (size_t i = 0; i < in.size(); ++i) {
            if (in[i] == '&') {
                if (in.compare(i, 4, "&lt;") == 0) { out.push_back('<'); i += 3; continue; }
                if (in.compare(i, 4, "&gt;") == 0) { out.push_back('>'); i += 3; continue; }
                if (in.compare(i, 5, "&amp;") == 0) { out.push_back('&'); i += 4; continue; }
                if (in.compare(i, 6, "&quot;") == 0) { out.push_back('"'); i += 5; continue; }
                if (in.compare(i, 6, "&apos;") == 0) { out.push_back('\''); i += 5; continue; }
            }
            out.push_back(in[i]);
        }
        return out;
    }

    std::string ParseName() {
        std::string name;
        while (pos_ < src_.size()) {
            char c = Peek();
            if (std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '-' || c == ':' || c == '.') {
                name.push_back(Get());
            } else {
                break;
            }
        }
        return name;
    }

    std::optional<std::string> ParseQuoted() {
        char quote = Get();
        if (quote != '"' && quote != '\'') {
            error_ = "Expected attribute quote at line " + std::to_string(line_);
            return std::nullopt;
        }
        std::string val;
        while (pos_ < src_.size() && Peek() != quote) {
            val.push_back(Get());
        }
        if (Peek() != quote) {
            error_ = "Unterminated attribute value at line " + std::to_string(line_);
            return std::nullopt;
        }
        Get();
        return UnescapeEntities(val);
    }

    std::optional<XmlNode> ParseElement() {
        if (!SkipMisc()) return std::nullopt;
        if (Peek() != '<') {
            error_ = "Expected '<' at line " + std::to_string(line_);
            return std::nullopt;
        }
        Get();  // '<'
        XmlNode node;
        node.line = line_;
        node.tag = ParseName();
        if (node.tag.empty()) {
            error_ = "Empty XML tag name at line " + std::to_string(line_);
            return std::nullopt;
        }

        while (pos_ < src_.size()) {
            SkipWs();
            if (StartsWith("/>")) {
                pos_ += 2;
                return node;
            }
            if (Peek() == '>') {
                Get();
                break;
            }
            std::string attr_name = ParseName();
            if (attr_name.empty()) {
                error_ = "Expected attribute name in <" + node.tag + "> at line " + std::to_string(line_);
                return std::nullopt;
            }
            SkipWs();
            if (Peek() != '=') {
                error_ = "Expected '=' after attribute '" + attr_name + "' at line " + std::to_string(line_);
                return std::nullopt;
            }
            Get();
            SkipWs();
            auto attr_val = ParseQuoted();
            if (!attr_val) return std::nullopt;
            node.attrs[attr_name] = std::move(*attr_val);
        }

        // Parse children and text until </tag>
        while (pos_ < src_.size()) {
            if (StartsWith("<!--")) {
                if (!SkipMisc()) return std::nullopt;
                continue;
            }
            if (StartsWith("<![CDATA[")) {
                pos_ += 9;
                while (pos_ < src_.size() && !StartsWith("]]>")) {
                    node.text.push_back(Get());
                }
                if (!StartsWith("]]>")) {
                    error_ = "Unterminated CDATA at line " + std::to_string(line_);
                    return std::nullopt;
                }
                pos_ += 3;
                continue;
            }
            if (StartsWith("</")) {
                pos_ += 2;
                std::string close_tag = ParseName();
                SkipWs();
                if (Peek() != '>') {
                    error_ = "Expected '>' in closing tag </" + close_tag + "> at line " + std::to_string(line_);
                    return std::nullopt;
                }
                Get();
                if (close_tag != node.tag) {
                    error_ = "Mismatched closing tag </" + close_tag + "> for <" + node.tag +
                             "> at line " + std::to_string(line_);
                    return std::nullopt;
                }
                return node;
            }
            if (Peek() == '<') {
                auto child = ParseElement();
                if (!child) return std::nullopt;
                node.children.push_back(std::move(*child));
            } else {
                std::string chunk;
                while (pos_ < src_.size() && Peek() != '<') {
                    chunk.push_back(Get());
                }
                node.text += UnescapeEntities(chunk);
            }
        }

        error_ = "Unexpected EOF before closing </" + node.tag + ">";
        return std::nullopt;
    }

    std::optional<XmlNode> ParseDocument() {
        // Strip UTF-8 BOM if present
        if (src_.size() >= 3 &&
            static_cast<unsigned char>(src_[0]) == 0xEF &&
            static_cast<unsigned char>(src_[1]) == 0xBB &&
            static_cast<unsigned char>(src_[2]) == 0xBF) {
            pos_ = 3;
        }
        if (!SkipMisc()) return std::nullopt;
        return ParseElement();
    }

    const std::string& src_;
    size_t pos_ = 0;
    int line_ = 1;
    std::string error_;
};

}  // namespace gs::tools

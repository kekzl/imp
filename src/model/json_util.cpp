#include "model/json_util.h"
#include "core/cuda_static_reset.h"
#include "core/logging.h"

#include <algorithm>
#include <charconv>
#include <iterator>
#include <mutex>
#include <string_view>
#include <unordered_set>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace imp {

JsonParser::JsonParser(std::string_view data, size_t max_nodes)
    : data_(data.data()), len_(data.size()), pos_(0), max_nodes_(max_nodes) {}

char JsonParser::peek() const {
    if (pos_ >= len_)
        return '\0';
    return data_[pos_];
}

char JsonParser::advance() {
    if (pos_ >= len_) {
        error_ = true;
        return '\0';
    }
    return data_[pos_++];
}

void JsonParser::skip_ws() {
    while (pos_ < len_ &&
           (data_[pos_] == ' ' || data_[pos_] == '\t' || data_[pos_] == '\n' || data_[pos_] == '\r')) {
        pos_++;
    }
}

bool JsonParser::expect(char c) {
    skip_ws();
    if (peek() == c) {
        advance();
        return true;
    }
    error_ = true;
    return false;
}

int JsonParser::hex_digit(char c) {
    if (c >= '0' && c <= '9')
        return c - '0';
    if (c >= 'a' && c <= 'f')
        return 10 + c - 'a';
    if (c >= 'A' && c <= 'F')
        return 10 + c - 'A';
    return -1;
}

uint32_t JsonParser::parse_u4() {
    uint32_t v = 0;
    for (int i = 0; i < 4; i++) {
        if (pos_ >= len_) {
            error_ = true;
            return 0;
        }
        int d = hex_digit(data_[pos_++]);
        if (d < 0) {
            error_ = true;
            return 0;
        }
        v = (v << 4) | d;
    }
    return v;
}

void JsonParser::append_codepoint_utf8(std::string& s, uint32_t cp) {
    if (cp < 0x80) {
        s += static_cast<char>(cp);
    } else if (cp < 0x800) {
        s += static_cast<char>(0xC0 | (cp >> 6));
        s += static_cast<char>(0x80 | (cp & 0x3F));
    } else if (cp < 0x10000) {
        s += static_cast<char>(0xE0 | (cp >> 12));
        s += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
        s += static_cast<char>(0x80 | (cp & 0x3F));
    } else if (cp < 0x110000) {
        s += static_cast<char>(0xF0 | (cp >> 18));
        s += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
        s += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
        s += static_cast<char>(0x80 | (cp & 0x3F));
    }
}

JValue JsonParser::parse() {
    skip_ws();
    return parse_value();
}

JValue JsonParser::parse_value() {
    DepthGuard guard(*this);
    if (depth_ > kMaxDepth || ++nodes_ > max_nodes_) {
        error_ = true;
        return {};
    }
    skip_ws();
    if (error_)
        return {};
    char c = peek();
    if (c == '"')
        return parse_string_value();
    if (c == '{')
        return parse_object();
    if (c == '[')
        return parse_array();
    if (c == 't' || c == 'f')
        return parse_bool();
    if (c == 'n')
        return parse_null();
    if (c == '-' || (c >= '0' && c <= '9'))
        return parse_number();
    error_ = true;
    return {};
}

JValue JsonParser::parse_string_value() {
    JValue v;
    v.type = JType::STRING;
    v.str_val = parse_string_raw();
    return v;
}

std::string JsonParser::parse_string_raw() {
    if (!expect('"'))
        return "";
    std::string s;
    while (pos_ < len_) {
        char c = advance();
        if (c == '"')
            return s;
        if (c == '\\') {
            if (pos_ >= len_) {
                error_ = true;
                return s;
            }
            char esc = advance();
            switch (esc) {
                case '"':
                    s += '"';
                    break;
                case '\\':
                    s += '\\';
                    break;
                case '/':
                    s += '/';
                    break;
                case 'b':
                    s += '\b';
                    break;
                case 'f':
                    s += '\f';
                    break;
                case 'n':
                    s += '\n';
                    break;
                case 'r':
                    s += '\r';
                    break;
                case 't':
                    s += '\t';
                    break;
                case 'u': {
                    uint32_t cp = parse_u4();
                    // UTF-16 surrogate pair handling
                    if (cp >= 0xD800 && cp <= 0xDBFF) {
                        if (pos_ + 1 < len_ && data_[pos_] == '\\' && data_[pos_ + 1] == 'u') {
                            pos_ += 2;
                            uint32_t lo = parse_u4();
                            if (lo >= 0xDC00 && lo <= 0xDFFF) {
                                cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                            }
                        }
                    }
                    append_codepoint_utf8(s, cp);
                    break;
                }
                default:
                    s += esc;
                    break;
            }
        } else {
            s += c;
        }
    }
    error_ = true;
    return s;
}

JValue JsonParser::parse_number() {
    JValue v;
    v.type = JType::NUMBER;
    size_t start = pos_;
    if (peek() == '-')
        advance();
    while (pos_ < len_ && data_[pos_] >= '0' && data_[pos_] <= '9')
        advance();
    if (pos_ < len_ && data_[pos_] == '.') {
        advance();
        while (pos_ < len_ && data_[pos_] >= '0' && data_[pos_] <= '9')
            advance();
    }
    if (pos_ < len_ && (data_[pos_] == 'e' || data_[pos_] == 'E')) {
        advance();
        if (pos_ < len_ && (data_[pos_] == '+' || data_[pos_] == '-'))
            advance();
        while (pos_ < len_ && data_[pos_] >= '0' && data_[pos_] <= '9')
            advance();
    }
    // from_chars, not std::stod: "-" alone threw invalid_argument and 1e999
    // out_of_range through every loader that shares this parser.
    auto [ptr, ec] = std::from_chars(data_ + start, data_ + pos_, v.num_val);
    if (ec != std::errc{} || ptr != data_ + pos_) {
        error_ = true;
        return {};
    }
    return v;
}

JValue JsonParser::parse_object() {
    JValue v;
    v.type = JType::OBJECT;
    if (!expect('{'))
        return v;
    skip_ws();
    if (peek() == '}') {
        advance();
        return v;
    }
    while (!error_) {
        skip_ws();
        std::string key = parse_string_raw();
        if (!expect(':'))
            break;
        JValue val = parse_value();
        v.obj.emplace_back(std::move(key), std::move(val));
        skip_ws();
        if (peek() == ',') {
            advance();
            continue;
        }
        break;
    }
    (void)expect('}');  // failure sets error_, reported by ok()
    return v;
}

JValue JsonParser::parse_array() {
    JValue v;
    v.type = JType::ARRAY;
    if (!expect('['))
        return v;
    skip_ws();
    if (peek() == ']') {
        advance();
        return v;
    }
    while (!error_) {
        v.arr.push_back(parse_value());
        skip_ws();
        if (peek() == ',') {
            advance();
            continue;
        }
        break;
    }
    (void)expect(']');  // failure sets error_, reported by ok()
    return v;
}

JValue JsonParser::parse_bool() {
    JValue v;
    v.type = JType::NUMBER;
    if (peek() == 't') {
        for (int i = 0; i < 4 && pos_ < len_; i++)
            advance();
        v.num_val = 1.0;
    } else {
        for (int i = 0; i < 5 && pos_ < len_; i++)
            advance();
        v.num_val = 0.0;
    }
    return v;
}

JValue JsonParser::parse_null() {
    JValue v;
    v.type = JType::NUL;
    for (int i = 0; i < 4 && pos_ < len_; i++)
        advance();
    return v;
}

const JValue* jobj_find(const JValue& obj, const std::string& key) {
    for (const auto& kv : obj.obj) {
        if (kv.key == key) {
            kv.value.read = true;
            return &kv.value;
        }
    }
    return nullptr;
}

namespace {

void mark_subtree_read(const JValue& v) {
    for (const auto& m : v.obj) {
        m.value.read = true;
        mark_subtree_read(m.value);
    }
    for (const auto& e : v.arr)
        mark_subtree_read(e);
}

// Unread keys that change the output or the context of a language model.
bool key_matters(std::string_view key) {
    static constexpr std::string_view kKeys[] = {"model_max_length",
                                                 "max_position_embeddings",
                                                 "max_sequence_length",
                                                 "norm_topk_prob",
                                                 "moe_renormalize",
                                                 "sliding_window",
                                                 "rope_theta",
                                                 "rope_scaling",
                                                 "rope_parameters",
                                                 "layer_types",
                                                 "attn_logit_softcapping",
                                                 "final_logit_softcapping"};
    return std::find(std::begin(kKeys), std::end(kKeys), key) != std::end(kKeys);
}

// Judged on the file name and the section: a model directory may be called anything.
bool is_language_section(std::string_view path, std::string_view section) {
    const std::string_view file = path.substr(path.find_last_of("/") + 1);
    for (const std::string_view tower : {"vision", "audio"})
        if (file.contains(tower) || section.contains(tower))
            return false;
    return file != "tokenizer_config.json";
}

void collect_unread_lines(const std::string& path, const std::string& section, const JValue& obj, bool top,
                          std::vector<UnreadKeys>& out) {
    constexpr size_t kMaxNames = 64;
    const bool language = is_language_section(path, section);
    std::string names;
    bool matters = false;
    size_t n_unread = 0, n_read = 0;
    for (const auto& m : obj.obj) {
        if (m.value.read) {
            ++n_read;
            continue;
        }
        matters = matters || (language && key_matters(m.key));
        if (n_unread < kMaxNames)
            names += (n_unread == 0 ? ": " : ", ") + m.key;
        ++n_unread;
    }
    if (n_unread > kMaxNames)
        names += ", +" + std::to_string(n_unread - kMaxNames) + " more";
    // A nested object nobody looked into (a tensor map walked by iteration) is not a section;
    // a fully read object prints nothing (special_tokens_map.json "0 keys not read": 5 of 8 heroes).
    if (n_unread > 0 && (top || n_read > 0))
        out.push_back(
            {path + " [" + section + "]: " + std::to_string(n_unread) + " keys not read" + names, matters});
    if (!top && n_read == 0)
        return;
    for (const auto& m : obj.obj)
        if (m.value.read && m.value.type == JType::OBJECT)
            collect_unread_lines(path, section == "root" ? m.key : section + "." + m.key, m.value, false,
                                 out);
}

std::mutex g_unread_mu;
std::unordered_set<std::string> g_unread_logged;

// ~Engine and imp_gpu_release() run this registry: the next model load logs its lines again.
void unread_keys_rearm() {
    const std::lock_guard<std::mutex> lk(g_unread_mu);
    g_unread_logged.clear();
}
IMP_REGISTER_CUDA_STATIC_RESET(unread_keys_rearm);

}  // namespace

void jobj_mark_read(const JValue& obj, const std::string& key) {
    for (const auto& kv : obj.obj) {
        if (kv.key == key) {
            kv.value.read = true;
            mark_subtree_read(kv.value);
        }
    }
}

std::vector<UnreadKeys> unread_keys(const std::string& path, const std::string& section, const JValue& obj) {
    std::vector<UnreadKeys> out;
    collect_unread_lines(path, section, obj, true, out);
    return out;
}

void log_unread_keys(const std::string& path, const std::string& section, const JValue& obj) {
    for (const auto& [line, matters] : unread_keys(path, section, obj)) {
        {
            const std::lock_guard<std::mutex> lk(g_unread_mu);
            if (!g_unread_logged.insert(line).second)
                continue;
        }
        if (matters)
            IMP_LOG_WARN("%s", line.c_str());
        else
            IMP_LOG_INFO("%s", line.c_str());
    }
}

bool jobj_flag_or(const JValue& obj, const std::string& key, bool fallback) {
    const JValue* v = jobj_find(obj, key);
    return v && v->type == JType::NUMBER ? v->num_val != 0.0 : fallback;
}

std::string jobj_string_or_empty(const JValue& obj, const std::string& key) {
    std::string s;
    (void)jobj_get_string(obj, key, s);
    return s;
}

bool jobj_get_float(const JValue& obj, const std::string& key, float& out) {
    const JValue* v = jobj_find(obj, key);
    if (!v || v->type != JType::NUMBER)
        return false;
    out = static_cast<float>(v->num_val);
    return true;
}

bool jobj_get_string(const JValue& obj, const std::string& key, std::string& out) {
    const JValue* v = jobj_find(obj, key);
    if (!v || v->type != JType::STRING)
        return false;
    out = v->str_val;
    return true;
}

std::string read_file(const std::string& path) {
    int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0)
        return "";
    struct stat st {};
    if (fstat(fd, &st) != 0) {
        close(fd);
        return "";
    }
    std::string data(st.st_size, '\0');
    if (::read(fd, data.data(), st.st_size) != st.st_size) {
        close(fd);
        return "";
    }
    close(fd);
    return data;
}

bool parse_json_file(const std::string& path, JValue& out) {
    std::string data = read_file(path);
    if (data.empty())
        return false;

    JsonParser parser(data);
    out = parser.parse();
    if (!parser.ok() || out.type != JType::OBJECT) {
        IMP_LOG_WARN("failed to parse JSON: %s", path.c_str());
        return false;
    }
    return true;
}

}  // namespace imp

#include "core/migrations.hpp"
#include "core/migrations_early.hpp"
#include "core/migrations_legacy.hpp"

#include "core/graph_store.hpp"
#include "core/save_file.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <limits>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace cn::app {

static_assert(
    kTargetMigration == kCurrentMigration,
    "Migration target must stay synchronized with kCurrentMigration"
);

namespace {

inline uint32_t rotl32(uint32_t x, uint32_t n) noexcept {
    return (x << n) | (x >> (32u - n));
}

inline uint32_t load_be32(const uint8_t* p) noexcept {
    return (static_cast<uint32_t>(p[0]) << 24u)
        | (static_cast<uint32_t>(p[1]) << 16u)
        | (static_cast<uint32_t>(p[2]) << 8u)
        | static_cast<uint32_t>(p[3]);
}

// Self-contained FIPS 180-4 / RFC 3174 SHA-1 for deterministic RFC 4122 UUIDv5.
class Sha1 {
public:
    void update(const uint8_t* data, size_t len) noexcept {
        if (len == 0) return;
        total_bytes_ += static_cast<uint64_t>(len);

        if (block_len_ > 0) {
            const size_t take = std::min(len, size_t{64} - block_len_);
            std::memcpy(block_ + block_len_, data, take);
            block_len_ += take;
            data += take;
            len -= take;
            if (block_len_ == 64) {
                compress(block_);
                block_len_ = 0;
            }
        }

        while (len >= 64) {
            compress(data);
            data += 64;
            len -= 64;
        }

        if (len > 0) {
            std::memcpy(block_, data, len);
            block_len_ = len;
        }
    }

    std::array<uint8_t, 20> finalize() noexcept {
        const uint64_t bit_len = total_bytes_ * 8ULL;
        block_[block_len_++] = 0x80u;
        if (block_len_ > 56) {
            if (block_len_ < 64) {
                std::memset(block_ + block_len_, 0, 64 - block_len_);
            }
            compress(block_);
            block_len_ = 0;
        }
        if (block_len_ < 56) {
            std::memset(block_ + block_len_, 0, 56 - block_len_);
        }
        for (size_t i = 0; i < 8; ++i) {
            block_[56 + i] = static_cast<uint8_t>((bit_len >> (56u - i * 8u)) & 0xFFu);
        }
        compress(block_);

        std::array<uint8_t, 20> digest{};
        for (size_t i = 0; i < 5; ++i) {
            digest[i * 4 + 0] = static_cast<uint8_t>((state_[i] >> 24u) & 0xFFu);
            digest[i * 4 + 1] = static_cast<uint8_t>((state_[i] >> 16u) & 0xFFu);
            digest[i * 4 + 2] = static_cast<uint8_t>((state_[i] >> 8u) & 0xFFu);
            digest[i * 4 + 3] = static_cast<uint8_t>(state_[i] & 0xFFu);
        }
        return digest;
    }

private:
    void compress(const uint8_t block[64]) noexcept {
        std::array<uint32_t, 80> w{};
        for (size_t i = 0; i < 16; ++i) {
            w[i] = load_be32(block + i * 4);
        }
        for (size_t i = 16; i < 80; ++i) {
            w[i] = rotl32(w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16], 1u);
        }

        uint32_t a = state_[0];
        uint32_t b = state_[1];
        uint32_t c = state_[2];
        uint32_t d = state_[3];
        uint32_t e = state_[4];

        for (size_t i = 0; i < 80; ++i) {
            uint32_t f = 0;
            uint32_t k = 0;
            if (i < 20) {
                f = (b & c) | ((~b) & d);
                k = 0x5A827999u;
            } else if (i < 40) {
                f = b ^ c ^ d;
                k = 0x6ED9EBA1u;
            } else if (i < 60) {
                f = (b & c) | (b & d) | (c & d);
                k = 0x8F1BBCDCu;
            } else {
                f = b ^ c ^ d;
                k = 0xCA62C1D6u;
            }
            const uint32_t temp = rotl32(a, 5u) + f + e + k + w[i];
            e = d;
            d = c;
            c = rotl32(b, 30u);
            b = a;
            a = temp;
        }

        state_[0] += a;
        state_[1] += b;
        state_[2] += c;
        state_[3] += d;
        state_[4] += e;
    }

    std::array<uint32_t, 5> state_ = {
        0x67452301u, 0xEFCDAB89u, 0x98BADCFEu, 0x10325476u, 0xC3D2E1F0u
    };
    uint64_t total_bytes_ = 0;
    uint8_t block_[64]{};
    size_t block_len_ = 0;
};

// src/common/util.ts::deriveUniqueId namespace: 48f168a5-48dc-48b3-a7c7-2c3eedb08602
constexpr std::array<uint8_t, 16> kDeriveUniqueIdNamespace = {
    0x48u, 0xf1u, 0x68u, 0xa5u,
    0x48u, 0xdcu,
    0x48u, 0xb3u,
    0xa7u, 0xc7u,
    0x2cu, 0x3eu, 0xedu, 0xb0u, 0x86u, 0x02u,
};

bool is_ascii_js_ws(unsigned char c) noexcept {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\v' || c == '\f';
}

bool is_ecmascript_ws_3byte(unsigned char b0, unsigned char b1, unsigned char b2) noexcept {
    if (b0 == 0xE1u) return b1 == 0x9Au && b2 == 0x80u; // U+1680 Ogham Space Mark
    if (b0 == 0xE2u) {
        if (b1 == 0x80u) {
            return (b2 >= 0x80u && b2 <= 0x8Au) // U+2000..U+200A
                || b2 == 0xA8u                  // U+2028 Line Separator
                || b2 == 0xA9u                  // U+2029 Paragraph Separator
                || b2 == 0xAFu;                 // U+202F Narrow NBSP
        }
        return b1 == 0x81u && b2 == 0x9Fu;      // U+205F Medium Mathematical Space
    }
    if (b0 == 0xE3u) return b1 == 0x80u && b2 == 0x80u; // U+3000 Ideographic Space
    if (b0 == 0xEFu) return b1 == 0xBBu && b2 == 0xBFu; // U+FEFF BOM / ZWNBSP
    return false;
}

double js_to_number(const JsonValue& v, int depth = 0) noexcept {
    if (depth > 16) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    switch (v.kind()) {
        case JsonValue::Kind::Null:
            return 0.0;
        case JsonValue::Kind::Bool:
            return v.as_bool() ? 1.0 : 0.0;
        case JsonValue::Kind::Number:
            return v.as_number();
        case JsonValue::Kind::String:
            return ecmascript_string_to_number(v.as_string());
        case JsonValue::Kind::Array: {
            const auto& arr = v.as_array();
            if (arr.empty()) return 0.0;
            if (arr.size() == 1) {
                const JsonValue& elem = arr[0];
                if (elem.is_null()) return 0.0;
                if (elem.is_number()) return elem.as_number();
                if (elem.is_string()) return ecmascript_string_to_number(elem.as_string());
                if (elem.is_array()) return js_to_number(elem, depth + 1);
                return std::numeric_limits<double>::quiet_NaN();
            }
            return std::numeric_limits<double>::quiet_NaN();
        }
        case JsonValue::Kind::Object:
            return std::numeric_limits<double>::quiet_NaN();
    }
    return std::numeric_limits<double>::quiet_NaN();
}

// Exact ECMAScript ToUint32 / ToInt32 bit pattern without signed-overflow UB.
uint32_t js_to_uint32(double d) noexcept {
    if (!std::isfinite(d) || d == 0.0) {
        return 0u;
    }
    const double t = std::trunc(d);
    double m = std::fmod(t, 4294967296.0);
    if (m < 0.0) {
        m += 4294967296.0;
    }
    return static_cast<uint32_t>(m);
}

bool js_to_boolean_number(double d) noexcept {
    return d != 0.0 && !std::isnan(d);
}

// Exact ECMAScript ToBoolean(value) semantics.
bool js_to_boolean(const JsonValue& v) noexcept {
    switch (v.kind()) {
        case JsonValue::Kind::Null: return false;
        case JsonValue::Kind::Bool: return v.as_bool();
        case JsonValue::Kind::Number: return js_to_boolean_number(v.as_number());
        case JsonValue::Kind::String: return !v.as_string().empty();
        case JsonValue::Kind::Array:
        case JsonValue::Kind::Object:
            return true;
    }
    return false;
}

std::string js_to_string(const JsonValue& v, int depth = 0) {
    if (depth > 16) return {};
    switch (v.kind()) {
        case JsonValue::Kind::Null: return "null";
        case JsonValue::Kind::Bool: return v.as_bool() ? "true" : "false";
        case JsonValue::Kind::Number: {
            const double d = v.as_number();
            if (std::isnan(d)) return "NaN";
            if (std::isinf(d)) return d < 0.0 ? "-Infinity" : "Infinity";
            return format_js_number(d);
        }
        case JsonValue::Kind::String: return v.as_string();
        case JsonValue::Kind::Array: {
            std::string out;
            const auto& arr = v.as_array();
            for (size_t i = 0; i < arr.size(); ++i) {
                if (i > 0) out.push_back(',');
                if (!arr[i].is_null()) {
                    out.append(js_to_string(arr[i], depth + 1));
                }
            }
            return out;
        }
        case JsonValue::Kind::Object: return "[object Object]";
    }
    return {};
}

std::string replace_first(std::string_view input, std::string_view search, std::string_view replacement) {
    const size_t pos = input.find(search);
    if (pos == std::string_view::npos) {
        return std::string(input);
    }
    std::string out;
    out.reserve(input.size() - search.size() + replacement.size());
    out.append(input.substr(0, pos));
    out.append(replacement);
    out.append(input.substr(pos + search.size()));
    return out;
}

bool is_finite_number(const JsonValue* v) noexcept {
    return v && v->is_number() && std::isfinite(v->as_number());
}

bool is_valid_video_preset(const JsonValue* v) noexcept {
    if (!v || !v->is_string()) {
        return false;
    }
    const std::string_view s = v->as_string();
    return s == "ultrafast" || s == "superfast" || s == "veryfast" || s == "fast"
        || s == "medium" || s == "slow" || s == "slower" || s == "veryslow";
}

bool is_valid_video_crf(const JsonValue* v) noexcept {
    if (!is_finite_number(v)) {
        return false;
    }
    const double d = v->as_number();
    return std::trunc(d) == d && d >= 0.0 && d <= 51.0;
}

const char* legacy_video_container_key(std::string_view encoder) noexcept {
    if (encoder == "libx264") return "4";
    if (encoder == "libx265") return "5";
    if (encoder == "ffv1") return "6";
    if (encoder == "libvpx-vp9") return "7";
    return nullptr;
}

bool is_compatible_legacy_video_pair(std::string_view encoder, std::string_view container) noexcept {
    if (encoder == "libx264") {
        return container == "mkv" || container == "mp4" || container == "mov" || container == "avi";
    }
    if (encoder == "libx265") {
        return container == "mkv" || container == "mp4" || container == "mov";
    }
    if (encoder == "ffv1") {
        return container == "mkv";
    }
    if (encoder == "libvpx-vp9") {
        return container == "mkv" || container == "mp4" || container == "webm";
    }
    return false;
}

bool legacy_video_encoder_uses_preset(std::string_view encoder) noexcept {
    return encoder == "libx264" || encoder == "libx265";
}

bool legacy_video_encoder_uses_crf(std::string_view encoder) noexcept {
    return encoder == "libx264" || encoder == "libx265" || encoder == "libvpx-vp9";
}

bool is_valid_legacy_audio_setting(std::string_view value, bool is_webm) noexcept {
    if (value == "auto" || value == "transcode" || value == "none") {
        return true;
    }
    return !is_webm && value == "copy";
}

void copy_if_present(JsonValue& dst, const char* dst_key, const JsonValue& src, const char* src_key) {
    if (const JsonValue* v = src.find(src_key)) {
        dst.set(dst_key, *v);
    }
}

constexpr auto kLegacyDisabledFfmpegParameters = "legacyDisabledFfmpegParameters";

bool preserve_disabled_ffmpeg_parameters(JsonValue& inputs, const JsonValue* text, std::string& error) {
    if (!text || !text->is_string() || text->as_string().empty()) return true;
    if (const auto* prior = inputs.find(kLegacyDisabledFfmpegParameters)) {
        if (*prior == *text) return true;
        error = "Legacy Save Video node has conflicting saved disabled FFmpeg parameters;"
            " opened view-only to protect both values.";
        return false;
    }
    inputs.set(kLegacyDisabledFfmpegParameters, *text);
    return true;
}

void assign_or_erase(JsonValue& dst, std::string_view dst_key, const JsonValue* src_val) {
    if (src_val) {
        dst.set(std::string(dst_key), *src_val);
    } else {
        dst.erase(dst_key);
    }
}

JsonValue* require_input_data_object(JsonValue& data_obj, std::string_view schema_id, std::string& error) {
    JsonValue* ind = data_obj.find("inputData");
    if (!ind || !ind->is_object()) {
        error = "node '" + std::string(schema_id) + "' is missing a valid inputData object for migration";
        return nullptr;
    }
    return ind;
}

bool clone_optional_input_data(
    const JsonValue& data_obj,
    std::string_view schema_id,
    JsonValue& out_copy,
    std::string& error
) {
    const JsonValue* ind = data_obj.find("inputData");
    if (!ind || ind->is_null()) {
        out_copy = JsonValue::make_object();
        return true;
    }
    if (!ind->is_object()) {
        error = "node '" + std::string(schema_id) + "' has a non-object inputData field";
        return false;
    }
    out_copy = *ind;
    return true;
}

bool require_position_xy(
    const JsonValue& node,
    std::string_view context,
    double& out_x,
    double& out_y,
    std::string& error
) {
    const JsonValue* pos_v = node.find("position");
    if (!pos_v || !pos_v->is_object()) {
        error = std::string(context) + " is missing a valid position object";
        return false;
    }
    const JsonValue* px_v = pos_v->find("x");
    const JsonValue* py_v = pos_v->find("y");
    if (!is_finite_number(px_v) || !is_finite_number(py_v)) {
        error = std::string(context) + " has non-finite or missing position coordinates";
        return false;
    }
    out_x = px_v->as_number();
    out_y = py_v->as_number();
    return true;
}

// Migration 31: saveImageWebPLossless (src/common/migrations.ts)
bool migrate_31_save_image_webp_lossless(JsonValue::Array& nodes, JsonValue::Array& /*edges*/, std::string& error) {
    for (auto& node : nodes) {
        JsonValue* data_v = node.find("data");
        const std::string& schema_id = data_v->find("schemaId")->as_string();
        if (schema_id != "chainner:image:save") {
            continue;
        }
        JsonValue* ind = require_input_data_object(*data_v, schema_id, error);
        if (!ind) return false;

        if (const JsonValue* fmt = ind->find("4"); fmt && fmt->is_string() && fmt->as_string() == "webp-lossless") {
            ind->set("4", "webp");
            ind->set("14", 1);
        }
    }
    return true;
}

// Migration 32: unifiedCrop (src/common/migrations.ts)
bool migrate_32_unified_crop(JsonValue::Array& nodes, JsonValue::Array& edges, std::string& error) {
    std::unordered_map<std::string, std::string> handle_map;
    auto change_input_id = [&](const std::string& node_id, int from, int to) {
        handle_map[node_id + "-" + std::to_string(from)] = node_id + "-" + std::to_string(to);
    };

    for (auto& node : nodes) {
        JsonValue* id_v = node.find("id");
        JsonValue* data_v = node.find("data");
        const std::string& node_id = id_v->as_string();
        const std::string schema_id = data_v->find("schemaId")->as_string();

        if (schema_id == "chainner:image:crop_border") {
            JsonValue* ind = require_input_data_object(*data_v, schema_id, error);
            if (!ind) return false;

            const JsonValue old_data = *ind;
            JsonValue new_data = JsonValue::make_object();
            new_data.set("1", 0);
            copy_if_present(new_data, "2", old_data, "1");

            data_v->set("schemaId", "chainner:image:crop");
            data_v->set("inputData", std::move(new_data));
            change_input_id(node_id, 1, 2);
        } else if (schema_id == "chainner:image:crop_edges") {
            JsonValue* ind = require_input_data_object(*data_v, schema_id, error);
            if (!ind) return false;

            const JsonValue old_data = *ind;
            JsonValue new_data = JsonValue::make_object();
            new_data.set("1", 1);
            copy_if_present(new_data, "3", old_data, "1");
            copy_if_present(new_data, "4", old_data, "2");
            copy_if_present(new_data, "5", old_data, "4");
            copy_if_present(new_data, "6", old_data, "3");

            data_v->set("schemaId", "chainner:image:crop");
            data_v->set("inputData", std::move(new_data));
            change_input_id(node_id, 1, 3);
            change_input_id(node_id, 2, 4);
            change_input_id(node_id, 3, 6);
            change_input_id(node_id, 4, 5);
        } else if (schema_id == "chainner:image:crop_offsets") {
            JsonValue* ind = require_input_data_object(*data_v, schema_id, error);
            if (!ind) return false;

            const JsonValue old_data = *ind;
            JsonValue new_data = JsonValue::make_object();
            new_data.set("1", 2);
            copy_if_present(new_data, "3", old_data, "1");
            copy_if_present(new_data, "4", old_data, "2");
            copy_if_present(new_data, "7", old_data, "3");
            copy_if_present(new_data, "8", old_data, "4");

            data_v->set("schemaId", "chainner:image:crop");
            data_v->set("inputData", std::move(new_data));
            change_input_id(node_id, 1, 3);
            change_input_id(node_id, 2, 4);
            change_input_id(node_id, 3, 7);
            change_input_id(node_id, 4, 8);
        }
    }

    if (handle_map.empty()) {
        return true;
    }

    for (auto& edge : edges) {
        const JsonValue* th_v = edge.find("targetHandle");
        if (!th_v || !th_v->is_string() || th_v->as_string().empty()) {
            continue;
        }
        if (const auto it = handle_map.find(th_v->as_string()); it != handle_map.end()) {
            edge.set("targetHandle", it->second);
        }
    }
    return true;
}

// Migration 33: writeOutputFrame (src/common/migrations.ts, repaired to exact M34/M35 layout)
bool migrate_33_write_output_frame(
    JsonValue::Array& nodes,
    JsonValue::Array& /*edges*/,
    std::string& error,
    bool& requires_view_only
) {
    for (auto& node : nodes) {
        JsonValue* data_v = node.find("data");
        const std::string& schema_id = data_v->find("schemaId")->as_string();
        if (schema_id != "chainner:image:simple_video_frame_iterator_save") {
            continue;
        }
        JsonValue* ind = require_input_data_object(*data_v, schema_id, error);
        if (!ind) return false;

        const JsonValue old_data = *ind;
        const JsonValue* v3 = old_data.find("3");
        if (!v3 || !v3->is_string()) {
            requires_view_only = true;
            error = "Legacy pre-v0.19 video writer is missing a recognizable videoType at input 3;"
                " opened view-only to protect legacy data.";
            return false;
        }

        const std::string_view video_type = v3->as_string();
        const char* video_encoder = nullptr;
        const char* h264_container = "mkv";
        const char* h265_container = "mkv";
        const char* ffv1_container = "mkv";
        const char* vp9_container = "webm";
        const char* none_container = "none";

        if (video_type == "mp4") {
            video_encoder = "libx264";
            h264_container = "mp4";
        } else if (video_type == "avi") {
            video_encoder = "libx264";
            h264_container = "avi";
        } else if (video_type == "mkv") {
            video_encoder = "libx264";
        } else if (video_type == "mkv-ffv1") {
            video_encoder = "ffv1";
        } else if (video_type == "webm") {
            video_encoder = "libvpx-vp9";
        } else if (video_type == "gif") {
            video_encoder = "none";
            none_container = "gif";
        } else if (video_type == "none") {
            video_encoder = "none";
        } else {
            requires_view_only = true;
            error = "Legacy pre-v0.19 video writer uses unsupported videoType '"
                + v3->as_string()
                + "'; opened view-only to protect legacy data.";
            return false;
        }

        // Video preset (old 4 -> 9) and CRF (old 5 -> 10)
        assign_or_erase(*ind, "9", old_data.find("4"));
        assign_or_erase(*ind, "10", old_data.find("5"));
        // Audio (JS Boolean(old[6]))
        const JsonValue* v6 = old_data.find("6");
        const bool copy_audio = v6 && js_to_boolean(*v6);

        // Emit the exact migration-34/35 Write Output Frame container layout:
        // 3=encoder, 4=h264, 5=h265, 6=ffv1, 7=vp9, 8=none_container.
        ind->set("3", video_encoder);
        ind->set("4", h264_container);
        ind->set("5", h265_container);
        ind->set("6", ffv1_container);
        ind->set("7", vp9_container);
        ind->set("8", none_container);

        ind->set("11", "none");
        ind->set("12", "none");
        if (copy_audio) {
            ind->set("11", "copy");
            ind->set("12", "copy");
            if (std::string_view(vp9_container) == "webm" && std::string_view(video_encoder) == "libvpx-vp9") {
                ind->set("12", "transcode");
            }
        }
        // Additional parameters (13=disabled, 14="") and drop obsolete pre-33 appended FPS slot.
        ind->set("13", 0);
        ind->set("14", "");
        ind->erase("15");
    }
    return true;
}

// Migration 34: separateNodeWidthAndInputHeight (src/common/migrations.ts)
bool migrate_34_separate_node_width_and_input_height(JsonValue::Array& nodes, JsonValue::Array& /*edges*/, std::string& error) {
    for (auto& node : nodes) {
        JsonValue* data_v = node.find("data");
        const JsonValue* input_size_v = data_v->find("inputSize");
        if (!input_size_v) {
            continue;
        }
        if (!input_size_v->is_object()) {
            error = "node '" + data_v->find("schemaId")->as_string() + "' has an invalid inputSize field";
            return false;
        }

        const JsonValue input_size = *input_size_v;
        data_v->erase("inputSize");

        JsonValue* input_height = data_v->find("inputHeight");
        if (!input_height || input_height->is_null()) {
            input_height = &data_v->set("inputHeight", JsonValue::make_object());
        } else if (!input_height->is_object()) {
            error = "node '" + data_v->find("schemaId")->as_string() + "' has an invalid inputHeight field";
            return false;
        }

        double max_width = 0.0;
        for (const auto& [input_id, size_val] : input_size.as_object()) {
            if (!size_val.is_object()) {
                error = "node '" + data_v->find("schemaId")->as_string() + "' has a non-object inputSize entry";
                return false;
            }
            const JsonValue* w_v = size_val.find("width");
            const double w = w_v ? js_to_number(*w_v) : std::numeric_limits<double>::quiet_NaN();
            if (std::isnan(max_width) || std::isnan(w)) {
                max_width = std::numeric_limits<double>::quiet_NaN();
            } else {
                max_width = std::max(max_width, w);
            }
            assign_or_erase(*input_height, input_id, size_val.find("height"));
        }

        if (std::isfinite(max_width)) {
            data_v->set("nodeWidth", max_width);
        } else {
            data_v->set("nodeWidth", nullptr);
        }
    }
    return true;
}

// Migration 35: oldToNewIterators (src/common/migrations.ts)
bool migrate_35_old_to_new_iterators(
    JsonValue::Array& nodes,
    JsonValue::Array& edges,
    std::string& error,
    bool& requires_view_only
) {
    JsonValue::Array new_nodes;
    JsonValue::Array new_edges;

    std::unordered_map<std::string, std::vector<size_t>> nodes_by_parent;
    for (size_t i = 0; i < nodes.size(); ++i) {
        if (const JsonValue* pn = nodes[i].find("parentNode"); pn && pn->is_string() && !pn->as_string().empty()) {
            nodes_by_parent[pn->as_string()].push_back(i);
        }
    }

    std::unordered_set<std::string> nodes_to_delete;

    auto find_sub_node_index = [&](const std::string& parent_id, std::string_view helper_schema) -> std::optional<size_t> {
        const auto it = nodes_by_parent.find(parent_id);
        if (it == nodes_by_parent.end()) return std::nullopt;
        for (size_t idx : it->second) {
            if (nodes[idx].find("data")->find("schemaId")->as_string() == helper_schema) {
                return idx;
            }
        }
        return std::nullopt;
    };

    auto shift_sub_node_positions = [&](const JsonValue& iter_node, const std::string& parent_id) -> bool {
        const auto it = nodes_by_parent.find(parent_id);
        if (it == nodes_by_parent.end() || it->second.empty()) {
            return true;
        }
        double parent_x = 0.0;
        double parent_y = 0.0;
        if (!require_position_xy(iter_node, "legacy iterator node", parent_x, parent_y, error)) {
            return false;
        }
        for (size_t idx : it->second) {
            double child_x = 0.0;
            double child_y = 0.0;
            if (!require_position_xy(nodes[idx], "legacy iterator child node", child_x, child_y, error)) {
                return false;
            }
            JsonValue* pos = nodes[idx].find("position");
            pos->set("x", child_x + parent_x);
            pos->set("y", child_y + parent_y);
        }
        return true;
    };

    auto rewire_source_edges = [&](const std::string& from_id, const std::string& to_id) {
        for (auto& edge : edges) {
            const JsonValue* src_v = edge.find("source");
            if (!src_v || !src_v->is_string() || src_v->as_string() != from_id) {
                continue;
            }
            if (const JsonValue* sh_v = edge.find("sourceHandle"); sh_v && sh_v->is_string()) {
                edge.set("sourceHandle", replace_first(sh_v->as_string(), from_id, to_id));
            }
            edge.set("source", to_id);
        }
    };

    auto make_new_iterator = [&](
        const JsonValue& iter_node,
        const std::string& iter_id,
        const char* new_schema_id,
        JsonValue& out_node
    ) -> bool {
        const JsonValue* orig_data = iter_node.find("data");
        JsonValue input_copy;
        if (!clone_optional_input_data(*orig_data, orig_data->find("schemaId")->as_string(), input_copy, error)) {
            return false;
        }
        JsonValue data_obj = *orig_data;
        data_obj.set("id", iter_id);
        data_obj.set("schemaId", new_schema_id);
        data_obj.set("inputData", std::move(input_copy));

        out_node = JsonValue::make_object();
        out_node.set("data", std::move(data_obj));
        out_node.set("id", iter_id);
        if (const JsonValue* pos = iter_node.find("position")) {
            out_node.set("position", *pos);
        }
        out_node.set("type", "newIterator");
        out_node.set("selected", false);
        return true;
    };

    auto standard_iterator_migration = [&](
        const JsonValue& iter_node,
        std::string_view helper_schema_id,
        const char* new_schema_id
    ) -> bool {
        const std::string iter_id = iter_node.find("id")->as_string();
        const auto helper_idx = find_sub_node_index(iter_id, helper_schema_id);
        const std::optional<std::string> helper_id = helper_idx.has_value()
            ? std::optional<std::string>(nodes[*helper_idx].find("id")->as_string())
            : std::nullopt;

        JsonValue new_iter;
        if (!make_new_iterator(iter_node, iter_id, new_schema_id, new_iter)) {
            return false;
        }
        new_nodes.push_back(std::move(new_iter));

        if (!shift_sub_node_positions(iter_node, iter_id)) {
            return false;
        }

        rewire_source_edges(iter_id, iter_id);
        if (helper_id.has_value()) {
            rewire_source_edges(*helper_id, iter_id);
        }

        nodes_to_delete.insert(iter_id);
        if (helper_id.has_value() && !helper_id->empty()) {
            nodes_to_delete.insert(*helper_id);
        }
        return true;
    };

    for (size_t i = 0; i < nodes.size(); ++i) {
        const std::string schema_id = nodes[i].find("data")->find("schemaId")->as_string();

        if (schema_id == "chainner:image:file_iterator") {
            if (!standard_iterator_migration(nodes[i], "chainner:image:file_iterator_load", "chainner:image:load_images")) {
                return false;
            }
        } else if (schema_id == "chainner:image:paired_image_file_iterator") {
            if (!standard_iterator_migration(nodes[i], "chainner:image:paired_file_iterator_load", "chainner:image:load_image_pairs")) {
                return false;
            }
        } else if (schema_id == "chainner:pytorch:model_file_iterator") {
            if (!standard_iterator_migration(nodes[i], "chainner:pytorch:model_iterator_load", "chainner:pytorch:load_models")) {
                return false;
            }
        } else if (schema_id == "chainner:ncnn:model_file_iterator") {
            if (!standard_iterator_migration(nodes[i], "chainner:ncnn:model_iterator_load", "chainner:ncnn:load_models")) {
                return false;
            }
        } else if (schema_id == "chainner:onnx:model_file_iterator") {
            if (!standard_iterator_migration(nodes[i], "chainner:onnx:model_iterator_load", "chainner:onnx:load_models")) {
                return false;
            }
        } else if (schema_id == "chainner:image:spritesheet_iterator") {
            if (!standard_iterator_migration(nodes[i], "chainner:image:spritesheet_iterator_load", "chainner:image:split_spritesheet")) {
                return false;
            }
            const std::string iter_id = nodes[i].find("id")->as_string();
            const auto append_idx = find_sub_node_index(iter_id, "chainner:image:spritesheet_iterator_save");
            if (append_idx.has_value()) {
                JsonValue& append_helper = nodes[*append_idx];
                const std::string append_id = append_helper.find("id")->as_string();
                const JsonValue* iter_data = nodes[i].find("data");
                const JsonValue* iter_ind = iter_data->find("inputData");
                if (!iter_ind || !iter_ind->is_object()) {
                    error = "spritesheet_iterator node is missing a valid inputData object";
                    return false;
                }

                JsonValue collector_input;
                if (!clone_optional_input_data(*append_helper.find("data"), "chainner:image:spritesheet_iterator_save", collector_input, error)) {
                    return false;
                }
                assign_or_erase(collector_input, "1", iter_ind->find("1"));
                assign_or_erase(collector_input, "2", iter_ind->find("2"));

                double ax = 0.0;
                double ay = 0.0;
                if (!require_position_xy(append_helper, "spritesheet_iterator_save helper node", ax, ay, error)) {
                    return false;
                }

                JsonValue collector_data = *iter_data;
                collector_data.set("id", append_id);
                collector_data.set("schemaId", "chainner:image:merge_spritesheet");
                collector_data.set("inputData", std::move(collector_input));
                if (const JsonValue* helper_disabled = append_helper.find("data")->find("isDisabled");
                    helper_disabled && helper_disabled->is_bool() && helper_disabled->as_bool()) {
                    collector_data.set("isDisabled", true);
                }

                JsonValue collector_pos = JsonValue::make_object();
                collector_pos.set("x", ax);
                collector_pos.set("y", ay);

                JsonValue new_collector = JsonValue::make_object();
                new_collector.set("data", std::move(collector_data));
                new_collector.set("id", append_id);
                new_collector.set("position", std::move(collector_pos));
                new_collector.set("type", "collector");
                new_collector.set("selected", false);

                new_nodes.push_back(std::move(new_collector));
                nodes_to_delete.insert(append_id);
            }
        } else if (schema_id == "chainner:image:video_frame_iterator") {
            const std::string iter_id = nodes[i].find("id")->as_string();
            const auto load_idx = find_sub_node_index(iter_id, "chainner:image:simple_video_frame_iterator_load");
            const auto save_idx = find_sub_node_index(iter_id, "chainner:image:simple_video_frame_iterator_save");

            const std::optional<std::string> load_id = load_idx.has_value()
                ? std::optional<std::string>(nodes[*load_idx].find("id")->as_string())
                : std::nullopt;
            const std::optional<std::string> save_id = save_idx.has_value()
                ? std::optional<std::string>(nodes[*save_idx].find("id")->as_string())
                : std::nullopt;

            JsonValue new_iter;
            if (!make_new_iterator(nodes[i], iter_id, "chainner:image:load_video", new_iter)) {
                return false;
            }
            new_nodes.push_back(std::move(new_iter));

            if (!shift_sub_node_positions(nodes[i], iter_id)) {
                return false;
            }

            rewire_source_edges(iter_id, iter_id);
            if (load_id.has_value()) {
                rewire_source_edges(*load_id, iter_id);
            }

            if (save_idx.has_value()) {
                JsonValue& save_helper = nodes[*save_idx];
                JsonValue* save_data = save_helper.find("data");
                JsonValue* save_ind = require_input_data_object(*save_data, "chainner:image:simple_video_frame_iterator_save", error);
                if (!save_ind) return false;

                const JsonValue* encoder_v = save_ind->find("3");
                if (!encoder_v || !encoder_v->is_string()) {
                    requires_view_only = true;
                    error = "Legacy video frame iterator save helper is missing a valid encoder at input 3;"
                        " opened view-only to protect legacy data.";
                    return false;
                }
                const std::string encoder_raw = encoder_v->as_string();
                const bool is_none_encoder = (encoder_raw == "none");
                bool emit_collector = false;
                bool is_gif_writer = false;
                const char* container_key = nullptr;
                std::string container_val;

                if (is_none_encoder) {
                    const JsonValue* none_container_v = save_ind->find("8");
                    if (!none_container_v || none_container_v->is_null()) {
                        // Historical encoder=none without a container did nothing.
                        emit_collector = false;
                    } else if (none_container_v->is_string()) {
                        const std::string_view none_container = none_container_v->as_string();
                        if (none_container == "none") {
                            // Historical encoder=none + container=none did nothing.
                            emit_collector = false;
                        } else if (none_container == "gif") {
                            // Historical encoder=none + container=gif was a real GIF writer.
                            emit_collector = true;
                            is_gif_writer = true;
                        } else {
                            requires_view_only = true;
                            error = "Legacy video frame iterator save helper uses encoder 'none' with unsupported container '"
                                + none_container_v->as_string()
                                + "'; opened view-only to protect legacy data.";
                            return false;
                        }
                    } else {
                        requires_view_only = true;
                        error = "Legacy video frame iterator save helper uses encoder 'none' with a non-string container value;"
                            " opened view-only to protect legacy data.";
                        return false;
                    }
                } else {
                    container_key = legacy_video_container_key(encoder_raw);
                    if (!container_key) {
                        requires_view_only = true;
                        error = "Legacy video frame iterator save helper uses unsupported encoder '"
                            + encoder_raw
                            + "'; opened view-only to protect legacy data.";
                        return false;
                    }
                    const JsonValue* container_v = save_ind->find(container_key);
                    if (!container_v || !container_v->is_string()) {
                        requires_view_only = true;
                        error = "Legacy video frame iterator save helper for encoder '" + encoder_raw
                            + "' is missing a valid container at input " + std::string(container_key)
                            + "; opened view-only to protect legacy data.";
                        return false;
                    }
                    container_val = container_v->as_string();
                    if (!is_compatible_legacy_video_pair(encoder_raw, container_val)) {
                        requires_view_only = true;
                        error = "Legacy video frame iterator save helper has incompatible encoder/container combination ('"
                            + encoder_raw + "' with '" + container_val
                            + "'); opened view-only to protect legacy data.";
                        return false;
                    }
                    emit_collector = true;
                }

                if (emit_collector) {
                    // Only ports 0 (Frame), 1 (Directory), and 2 (Video Name) existed as handle inputs.
                    for (const auto& edge : edges) {
                        const JsonValue* tgt_v = edge.find("target");
                        if (!tgt_v || !tgt_v->is_string() || tgt_v->as_string() != *save_id) {
                            continue;
                        }
                        const JsonValue* th_v = edge.find("targetHandle");
                        if (!th_v || !th_v->is_string() || th_v->as_string().empty()) {
                            requires_view_only = true;
                            error = "Legacy video frame iterator save helper has an incoming connection without a valid targetHandle;"
                                " opened view-only to protect legacy data.";
                            return false;
                        }
                        const auto parsed = parse_edge_handle(th_v->as_string());
                        if (!parsed.has_value()
                            || parsed->node_id != *save_id
                            || (parsed->port_id != 0 && parsed->port_id != 1 && parsed->port_id != 2)) {
                            requires_view_only = true;
                            error = "Legacy video frame iterator save helper has a connection on unsupported input handle '"
                                + th_v->as_string() + "'; opened view-only to protect legacy data.";
                            return false;
                        }
                    }

                    const JsonValue orig_save_ind = *save_ind;
                    const JsonValue* use_extra_v = orig_save_ind.find("13");
                    const bool use_extra = use_extra_v && js_to_boolean(*use_extra_v);
                    const JsonValue* extra_v = orig_save_ind.find("14");
                    if (use_extra && extra_v && !extra_v->is_null() && !extra_v->is_string()) {
                        requires_view_only = true;
                        error = "Legacy video frame iterator save helper has a non-string additional FFmpeg parameters value;"
                            " opened view-only to protect legacy data.";
                        return false;
                    }

                    JsonValue new_save_ind = JsonValue::make_object();
                    copy_if_present(new_save_ind, "0", orig_save_ind, "0");
                    copy_if_present(new_save_ind, "1", orig_save_ind, "1");
                    copy_if_present(new_save_ind, "2", orig_save_ind, "2");
                    copy_if_present(new_save_ind, "12", orig_save_ind, "13");
                    copy_if_present(new_save_ind, kLegacyDisabledFfmpegParameters,
                        orig_save_ind, kLegacyDisabledFfmpegParameters);
                    // Migration 39 handles disabled text after translating the helper's input IDs.
                    if (extra_v && extra_v->is_string()) {
                        new_save_ind.set("13", *extra_v);
                    }
                    bool connect_audio = false;

                    if (is_gif_writer) {
                        // Hand explicit no-encoder GIF record to migration 39, which translates
                        // (3="none", 4="gif") into Save Video's unified Format="gif" layout.
                        new_save_ind.set("3", "none");
                        new_save_ind.set("4", "gif");
                        if (const JsonValue* preset = orig_save_ind.find("9"); is_valid_video_preset(preset)) {
                            new_save_ind.set("8", *preset);
                        } else {
                            new_save_ind.set("8", "medium");
                        }
                        if (const JsonValue* crf = orig_save_ind.find("10"); is_valid_video_crf(crf)) {
                            new_save_ind.set("9", *crf);
                        } else {
                            new_save_ind.set("9", 23);
                        }
                        new_save_ind.set("10", "auto");
                        connect_audio = false;
                    } else {
                        const JsonValue* preset_v = orig_save_ind.find("9");
                        if (legacy_video_encoder_uses_preset(encoder_raw)) {
                            if (preset_v && !preset_v->is_null() && !is_valid_video_preset(preset_v)) {
                                requires_view_only = true;
                                error = "Legacy video frame iterator save helper has an unsupported preset value for encoder '"
                                    + encoder_raw + "'; opened view-only to protect legacy data.";
                                return false;
                            }
                            if (preset_v && !preset_v->is_null()) {
                                new_save_ind.set("8", *preset_v);
                            }
                        } else if (is_valid_video_preset(preset_v)) {
                            new_save_ind.set("8", *preset_v);
                        }

                        const JsonValue* crf_v = orig_save_ind.find("10");
                        if (legacy_video_encoder_uses_crf(encoder_raw)) {
                            if (crf_v && !crf_v->is_null() && !is_valid_video_crf(crf_v)) {
                                requires_view_only = true;
                                error = "Legacy video frame iterator save helper has an unsupported CRF value for encoder '"
                                    + encoder_raw + "'; opened view-only to protect legacy data.";
                                return false;
                            }
                            if (crf_v && !crf_v->is_null()) {
                                new_save_ind.set("9", *crf_v);
                            }
                        } else if (is_valid_video_crf(crf_v)) {
                            new_save_ind.set("9", *crf_v);
                        }

                        const bool is_vp9_webm = (encoder_raw == "libvpx-vp9" && container_val == "webm");
                        const JsonValue* active_audio_v = is_vp9_webm ? orig_save_ind.find("12") : orig_save_ind.find("11");
                        if (active_audio_v && !active_audio_v->is_null()) {
                            if (!active_audio_v->is_string()
                                || !is_valid_legacy_audio_setting(active_audio_v->as_string(), is_vp9_webm)) {
                                requires_view_only = true;
                                error = "Legacy video frame iterator save helper has an unsupported audio setting for '"
                                    + encoder_raw + "' / '" + container_val
                                    + "'; opened view-only to protect legacy data.";
                                return false;
                            }
                            new_save_ind.set(is_vp9_webm ? "11" : "10", *active_audio_v);
                            connect_audio = (active_audio_v->as_string() != "none");
                        } else {
                            // Historical AudioSettings / AudioReducedSettings defaulted to "auto".
                            new_save_ind.set(is_vp9_webm ? "11" : "10", "auto");
                            connect_audio = true;
                        }

                        new_save_ind.set("3", encoder_raw);
                        new_save_ind.set(container_key, container_val);
                    }

                    double sx = 0.0;
                    double sy = 0.0;
                    if (!require_position_xy(save_helper, "simple_video_frame_iterator_save helper node", sx, sy, error)) {
                        return false;
                    }

                    JsonValue collector_data = *nodes[i].find("data");
                    collector_data.set("id", *save_id);
                    collector_data.set("schemaId", "chainner:image:save_video");
                    collector_data.set("inputData", std::move(new_save_ind));
                    if (const JsonValue* helper_disabled = save_data->find("isDisabled");
                        helper_disabled && helper_disabled->is_bool() && helper_disabled->as_bool()) {
                        collector_data.set("isDisabled", true);
                    }

                    JsonValue collector_pos = JsonValue::make_object();
                    collector_pos.set("x", sx);
                    collector_pos.set("y", sy);

                    JsonValue new_collector = JsonValue::make_object();
                    new_collector.set("data", std::move(collector_data));
                    new_collector.set("id", *save_id);
                    new_collector.set("position", std::move(collector_pos));
                    new_collector.set("type", "collector");
                    new_collector.set("selected", false);

                    new_nodes.push_back(std::move(new_collector));
                    nodes_to_delete.insert(*save_id);

                    for (auto& edge : edges) {
                        const JsonValue* tgt_v = edge.find("target");
                        if (!tgt_v || !tgt_v->is_string() || tgt_v->as_string() != *save_id) {
                            continue;
                        }
                        if (const JsonValue* th_v = edge.find("targetHandle"); th_v && th_v->is_string()) {
                            edge.set("targetHandle", replace_first(th_v->as_string(), *save_id, *save_id));
                        }
                        edge.set("target", *save_id);
                    }

                    // Connect FPS
                    {
                        JsonValue fps_edge = JsonValue::make_object();
                        fps_edge.set("id", derive_unique_id(*save_id + "-fps"));
                        fps_edge.set("source", iter_id);
                        fps_edge.set("sourceHandle", iter_id + "-4");
                        fps_edge.set("target", *save_id);
                        fps_edge.set("targetHandle", *save_id + "-14");
                        fps_edge.set("type", "main");
                        fps_edge.set("animated", false);
                        fps_edge.set("data", JsonValue::make_object());
                        new_edges.push_back(std::move(fps_edge));
                    }

                    // Connect audio unless explicitly disabled (or GIF / encoder=none)
                    if (connect_audio) {
                        JsonValue audio_edge = JsonValue::make_object();
                        audio_edge.set("id", derive_unique_id(*save_id + "-audio"));
                        audio_edge.set("source", iter_id);
                        audio_edge.set("sourceHandle", iter_id + "-5");
                        audio_edge.set("target", *save_id);
                        audio_edge.set("targetHandle", *save_id + "-15");
                        audio_edge.set("type", "main");
                        audio_edge.set("animated", false);
                        audio_edge.set("data", JsonValue::make_object());
                        new_edges.push_back(std::move(audio_edge));
                    }
                }
            }

            nodes_to_delete.insert(iter_id);
            if (load_id.has_value() && !load_id->empty()) {
                nodes_to_delete.insert(*load_id);
            }
            if (save_id.has_value() && !save_id->empty()) {
                nodes_to_delete.insert(*save_id);
            }
        }
    }

    // Refuse silent catch-all deletion of unknown, orphaned, mismatched, or duplicate
    // legacy iterator / iteratorHelper nodes: fall back to view-only on the original file.
    for (const auto& node : nodes) {
        const std::string& nid = node.find("id")->as_string();
        if (nodes_to_delete.contains(nid)) {
            continue;
        }
        if (const JsonValue* t = node.find("type"); t && t->is_string()
            && (t->as_string() == "iterator" || t->as_string() == "iteratorHelper")) {
            const std::string& sid = node.find("data")->find("schemaId")->as_string();
            requires_view_only = true;
            error = "Legacy chain contains unsupported " + t->as_string() + " node '" + sid
                + "' that cannot be migrated safely without data loss; opened view-only to protect legacy data.";
            return false;
        }
    }

    std::unordered_set<std::string> replaced_node_ids;
    replaced_node_ids.reserve(new_nodes.size());
    for (const auto& nn : new_nodes) {
        if (const JsonValue* id_v = nn.find("id"); id_v && id_v->is_string()) {
            replaced_node_ids.insert(id_v->as_string());
        }
    }

    std::unordered_set<std::string> removed_without_replacement;
    for (const std::string& deleted_id : nodes_to_delete) {
        if (!replaced_node_ids.contains(deleted_id)) {
            removed_without_replacement.insert(deleted_id);
        }
    }

    JsonValue::Array filtered_nodes;
    filtered_nodes.reserve(nodes.size() + new_nodes.size());
    for (auto& node : nodes) {
        const std::string& nid = node.find("id")->as_string();
        if (nodes_to_delete.contains(nid)) {
            continue;
        }
        filtered_nodes.push_back(std::move(node));
    }
    for (auto& nn : new_nodes) {
        filtered_nodes.push_back(std::move(nn));
    }

    // Remove all truthy parentNode attributes on both top-level nodes and node.data.
    for (auto& node : filtered_nodes) {
        if (const JsonValue* pn = node.find("parentNode"); pn && js_to_boolean(*pn)) {
            node.erase("parentNode");
        }
        if (JsonValue* data_v = node.find("data"); data_v && data_v->is_object()) {
            if (const JsonValue* dpn = data_v->find("parentNode"); dpn && js_to_boolean(*dpn)) {
                data_v->erase("parentNode");
            }
        }
    }
    nodes = std::move(filtered_nodes);

    // On known conversions remove only newly dangling edges caused by an intentionally
    // removed helper or absorbed node with no replacement; preserve all unrelated edges.
    if (!removed_without_replacement.empty()) {
        auto references_removed = [&](const JsonValue& edge) -> bool {
            if (const JsonValue* src = edge.find("source");
                src && src->is_string() && removed_without_replacement.contains(src->as_string())) {
                return true;
            }
            if (const JsonValue* tgt = edge.find("target");
                tgt && tgt->is_string() && removed_without_replacement.contains(tgt->as_string())) {
                return true;
            }
            if (const JsonValue* sh = edge.find("sourceHandle"); sh && sh->is_string() && !sh->as_string().empty()) {
                if (const auto parsed = parse_edge_handle(sh->as_string());
                    parsed.has_value() && removed_without_replacement.contains(parsed->node_id)) {
                    return true;
                }
            }
            if (const JsonValue* th = edge.find("targetHandle"); th && th->is_string() && !th->as_string().empty()) {
                if (const auto parsed = parse_edge_handle(th->as_string());
                    parsed.has_value() && removed_without_replacement.contains(parsed->node_id)) {
                    return true;
                }
            }
            return false;
        };

        JsonValue::Array kept_edges;
        kept_edges.reserve(edges.size() + new_edges.size());
        for (auto& edge : edges) {
            if (!references_removed(edge)) {
                kept_edges.push_back(std::move(edge));
            }
        }
        for (auto& ne : new_edges) {
            kept_edges.push_back(std::move(ne));
        }
        edges = std::move(kept_edges);
    } else {
        edges.reserve(edges.size() + new_edges.size());
        for (auto& ne : new_edges) {
            edges.push_back(std::move(ne));
        }
    }
    return true;
}

// Migration 36: removeZIndexes (src/common/migrations.ts)
bool migrate_36_remove_z_indexes(JsonValue::Array& nodes, JsonValue::Array& edges, std::string& /*error*/) {
    for (auto& node : nodes) {
        if (const JsonValue* z = node.find("zIndex"); z && js_to_boolean(*z)) {
            node.erase("zIndex");
        }
    }
    for (auto& edge : edges) {
        if (const JsonValue* z = edge.find("zIndex"); z && js_to_boolean(*z)) {
            edge.erase("zIndex");
        }
    }
    return true;
}

// Migration 37: createBorderEdgesTileFillToPad (src/common/migrations.ts)
bool migrate_37_create_border_edges_tile_fill_to_pad(JsonValue::Array& nodes, JsonValue::Array& edges, std::string& error) {
    struct EdgeMapping {
        int from;
        int to;
    };
    std::unordered_map<std::string, std::vector<EdgeMapping>> by_node;

    for (auto& node : nodes) {
        JsonValue* id_v = node.find("id");
        JsonValue* data_v = node.find("data");
        const std::string& node_id = id_v->as_string();
        const std::string schema_id = data_v->find("schemaId")->as_string();

        if (schema_id == "chainner:image:create_border") {
            JsonValue* ind = require_input_data_object(*data_v, schema_id, error);
            if (!ind) return false;

            const JsonValue old_data = *ind;
            JsonValue new_data = JsonValue::make_object();
            copy_if_present(new_data, "1", old_data, "1");
            copy_if_present(new_data, "2", old_data, "3");
            new_data.set("3", 0); // BORDER
            copy_if_present(new_data, "4", old_data, "2");

            data_v->set("inputData", std::move(new_data));
            data_v->set("schemaId", "chainner:image:pad");
            auto& maps = by_node[node_id];
            maps.push_back({3, 2});
            maps.push_back({2, 4});
        } else if (schema_id == "chainner:image:create_edges") {
            JsonValue* ind = require_input_data_object(*data_v, schema_id, error);
            if (!ind) return false;

            const JsonValue old_data = *ind;
            JsonValue new_data = JsonValue::make_object();
            copy_if_present(new_data, "1", old_data, "1");
            copy_if_present(new_data, "2", old_data, "6");
            new_data.set("3", 1); // EDGES
            copy_if_present(new_data, "6", old_data, "2");
            copy_if_present(new_data, "5", old_data, "3");
            copy_if_present(new_data, "7", old_data, "4");
            copy_if_present(new_data, "8", old_data, "5");

            data_v->set("inputData", std::move(new_data));
            data_v->set("schemaId", "chainner:image:pad");
            auto& maps = by_node[node_id];
            maps.push_back({6, 2});
            maps.push_back({2, 6});
            maps.push_back({3, 5});
            maps.push_back({4, 7});
            maps.push_back({5, 8});
        } else if (schema_id == "chainner:image:tile_fill") {
            JsonValue* ind = require_input_data_object(*data_v, schema_id, error);
            if (!ind) return false;

            const JsonValue old_data = *ind;
            // Stock: const tileMode = oldData[3] ?? 0; 1: tileMode == 0 ? 3 : 4
            const JsonValue* tm_v = old_data.find("3");
            const bool tile_mode_is_zero = (!tm_v || tm_v->is_null()) || (js_to_number(*tm_v) == 0.0);

            JsonValue new_data = JsonValue::make_object();
            new_data.set("1", tile_mode_is_zero ? 3 : 4);
            new_data.set("3", 2); // OFFSETS
            new_data.set("5", 0);
            new_data.set("6", 0);
            copy_if_present(new_data, "9", old_data, "1");
            copy_if_present(new_data, "10", old_data, "2");

            data_v->set("inputData", std::move(new_data));
            data_v->set("schemaId", "chainner:image:pad");
            auto& maps = by_node[node_id];
            maps.push_back({1, 9});
            maps.push_back({2, 10});
        }
    }

    if (by_node.empty()) {
        return true;
    }

    for (auto& edge : edges) {
        const JsonValue* tgt_v = edge.find("target");
        const JsonValue* th_v = edge.find("targetHandle");
        if (!tgt_v || !tgt_v->is_string() || !th_v || !th_v->is_string()) {
            continue;
        }
        const auto it = by_node.find(tgt_v->as_string());
        if (it == by_node.end()) {
            continue;
        }
        const std::string& node_id = it->first;
        const std::string& current_handle = th_v->as_string();
        for (const auto& m : it->second) {
            if (current_handle == node_id + "-" + std::to_string(m.from)) {
                edge.set("targetHandle", node_id + "-" + std::to_string(m.to));
                break;
            }
        }
    }
    return true;
}

// Migration 38: unifiedResizeNode (src/common/migrations.ts)
bool migrate_38_unified_resize_node(JsonValue::Array& nodes, JsonValue::Array& edges, std::string& error) {
    struct EdgeMapping {
        int from;
        int to;
    };
    std::unordered_map<std::string, std::vector<EdgeMapping>> by_node;

    for (auto& node : nodes) {
        JsonValue* id_v = node.find("id");
        JsonValue* data_v = node.find("data");
        const std::string& node_id = id_v->as_string();
        const std::string schema_id = data_v->find("schemaId")->as_string();

        if (schema_id == "chainner:image:resize_resolution") {
            JsonValue* ind = require_input_data_object(*data_v, schema_id, error);
            if (!ind) return false;

            const JsonValue old_data = *ind;
            JsonValue new_data = JsonValue::make_object();
            new_data.set("1", 1); // ABSOLUTE
            copy_if_present(new_data, "3", old_data, "1");
            copy_if_present(new_data, "4", old_data, "2");
            copy_if_present(new_data, "5", old_data, "3");

            data_v->set("inputData", std::move(new_data));
            data_v->set("schemaId", "chainner:image:resize");
            auto& maps = by_node[node_id];
            maps.push_back({1, 3});
            maps.push_back({2, 4});
            maps.push_back({3, 5});
        } else if (schema_id == "chainner:image:resize_factor") {
            JsonValue* ind = require_input_data_object(*data_v, schema_id, error);
            if (!ind) return false;

            const JsonValue old_data = *ind;
            JsonValue new_data = JsonValue::make_object();
            new_data.set("1", 0); // PERCENTAGE
            copy_if_present(new_data, "2", old_data, "1");
            copy_if_present(new_data, "5", old_data, "2");

            data_v->set("inputData", std::move(new_data));
            data_v->set("schemaId", "chainner:image:resize");
            auto& maps = by_node[node_id];
            maps.push_back({1, 2});
            maps.push_back({2, 5});
        }
    }

    if (by_node.empty()) {
        return true;
    }

    for (auto& edge : edges) {
        const JsonValue* tgt_v = edge.find("target");
        const JsonValue* th_v = edge.find("targetHandle");
        if (!tgt_v || !tgt_v->is_string() || !th_v || !th_v->is_string()) {
            continue;
        }
        const auto it = by_node.find(tgt_v->as_string());
        if (it == by_node.end()) {
            continue;
        }
        const std::string& node_id = it->first;
        const std::string& current_handle = th_v->as_string();
        for (const auto& m : it->second) {
            if (current_handle == node_id + "-" + std::to_string(m.from)) {
                edge.set("targetHandle", node_id + "-" + std::to_string(m.to));
                break;
            }
        }
    }
    return true;
}

// Migration 39: saveVideoInputPR2514 (src/common/migrations.ts, guarded against unknown/incompatible records)
bool migrate_39_save_video_input_pr2514(
    JsonValue::Array& nodes,
    JsonValue::Array& /*edges*/,
    std::string& error,
    bool& requires_view_only
) {
    for (auto& node : nodes) {
        JsonValue* data_v = node.find("data");
        const std::string& schema_id = data_v->find("schemaId")->as_string();
        if (schema_id != "chainner:image:save_video") {
            continue;
        }

        JsonValue* ind = require_input_data_object(*data_v, schema_id, error);
        if (!ind) return false;
        const JsonValue old_data = *ind;

        const JsonValue* encoder_v = old_data.find("3");
        if (!encoder_v || !encoder_v->is_string()) {
            requires_view_only = true;
            error = "Legacy Save Video node is missing a valid encoder at input 3;"
                " opened view-only to protect legacy data.";
            return false;
        }
        const std::string& encoder_key = encoder_v->as_string();

        JsonValue new_data = JsonValue::make_object();
        copy_if_present(new_data, "0", old_data, "0");
        copy_if_present(new_data, "1", old_data, "1");
        copy_if_present(new_data, "2", old_data, "2");

        if (encoder_key == "none") {
            // Only accept explicit no-encoder GIF records (such as those handed off by migration 35).
            const JsonValue* gif_format_v = old_data.find("4");
            if (!gif_format_v || !gif_format_v->is_string() || gif_format_v->as_string() != "gif") {
                requires_view_only = true;
                error = "Legacy Save Video node uses encoder 'none' without GIF format;"
                    " opened view-only to protect legacy data.";
                return false;
            }
            new_data.set("4", "gif");
            // Current Save Video has no "none" VideoEncoder enum member; Format ("4") = "gif"
            // writes GIF with no video encoder while "3" = "libx264" remains valid for schema enforcement.
            new_data.set("3", "libx264");
            if (const JsonValue* preset_v = old_data.find("8"); is_valid_video_preset(preset_v)) {
                new_data.set("8", *preset_v);
            } else {
                new_data.set("8", "medium");
            }
            if (const JsonValue* crf_v = old_data.find("9"); is_valid_video_crf(crf_v)) {
                new_data.set("9", *crf_v);
            } else {
                new_data.set("9", 23);
            }
            new_data.set("10", "auto");
        } else {
            const char* container_key = legacy_video_container_key(encoder_key);
            if (!container_key) {
                requires_view_only = true;
                error = "Legacy Save Video node uses unsupported encoder '" + encoder_key
                    + "'; opened view-only to protect legacy data.";
                return false;
            }

            const JsonValue* format_v = old_data.find(container_key);
            if (!format_v || !format_v->is_string()) {
                requires_view_only = true;
                error = "Legacy Save Video node for encoder '" + encoder_key
                    + "' is missing a valid container at input " + std::string(container_key)
                    + "; opened view-only to protect legacy data.";
                return false;
            }
            const std::string& format_val = format_v->as_string();
            if (!is_compatible_legacy_video_pair(encoder_key, format_val)) {
                requires_view_only = true;
                error = "Legacy Save Video node has incompatible encoder/container combination ('"
                    + encoder_key + "' with '" + format_val
                    + "'); opened view-only to protect legacy data.";
                return false;
            }

            const JsonValue* preset_v = old_data.find("8");
            if (legacy_video_encoder_uses_preset(encoder_key)) {
                if (preset_v && !preset_v->is_null() && !is_valid_video_preset(preset_v)) {
                    requires_view_only = true;
                    error = "Legacy Save Video node has an unsupported preset value for encoder '"
                        + encoder_key + "'; opened view-only to protect legacy data.";
                    return false;
                }
                if (preset_v && !preset_v->is_null()) {
                    new_data.set("8", *preset_v);
                }
            } else if (is_valid_video_preset(preset_v)) {
                new_data.set("8", *preset_v);
            }

            const JsonValue* crf_v = old_data.find("9");
            if (legacy_video_encoder_uses_crf(encoder_key)) {
                if (crf_v && !crf_v->is_null() && !is_valid_video_crf(crf_v)) {
                    requires_view_only = true;
                    error = "Legacy Save Video node has an unsupported CRF value for encoder '"
                        + encoder_key + "'; opened view-only to protect legacy data.";
                    return false;
                }
                if (crf_v && !crf_v->is_null()) {
                    new_data.set("9", *crf_v);
                }
            } else if (is_valid_video_crf(crf_v)) {
                new_data.set("9", *crf_v);
            }

            const bool is_webm = (format_val == "webm");
            const JsonValue* audio_settings_v = is_webm ? old_data.find("11") : old_data.find("10");
            if (audio_settings_v && !audio_settings_v->is_null()) {
                if (!audio_settings_v->is_string()
                    || !is_valid_legacy_audio_setting(audio_settings_v->as_string(), is_webm)) {
                    requires_view_only = true;
                    error = "Legacy Save Video node has an unsupported audio setting for '"
                        + encoder_key + "' / '" + format_val
                        + "'; opened view-only to protect legacy data.";
                    return false;
                }
                new_data.set("10", *audio_settings_v);
            }

            new_data.set("4", *format_v);
            new_data.set("3", *encoder_v);
        }

        // A nonnumeric key survives Save As without becoming an executable input.
        const JsonValue* use_extra_v = old_data.find("12");
        copy_if_present(new_data, "12", old_data, "12");
        copy_if_present(new_data, kLegacyDisabledFfmpegParameters, old_data, kLegacyDisabledFfmpegParameters);
        const bool use_extra = use_extra_v && js_to_boolean(*use_extra_v);
        const JsonValue* extra_v = old_data.find("13");
        if (use_extra) {
            if (extra_v && !extra_v->is_null()) {
                if (!extra_v->is_string()) {
                    requires_view_only = true;
                    error = "Legacy Save Video node has a non-string additional FFmpeg parameters value;"
                        " opened view-only to protect legacy data.";
                    return false;
                }
                new_data.set("13", *extra_v);
            }
        } else if (!preserve_disabled_ffmpeg_parameters(new_data, extra_v, error)) {
            requires_view_only = true;
            return false;
        }

        if (const JsonValue* fps_v = old_data.find("14"); fps_v && !fps_v->is_null()) {
            if (fps_v->is_string() && fps_v->as_string().empty()) {
                // Drop stale empty string left by stock migration 35; FPS edge or schema default supplies FPS.
            } else if (is_finite_number(fps_v) && fps_v->as_number() >= 1.0) {
                new_data.set("14", *fps_v);
            } else {
                requires_view_only = true;
                error = "Legacy Save Video node has an unsupported FPS value at input 14;"
                    " opened view-only to protect legacy data.";
                return false;
            }
        }

        data_v->set("inputData", std::move(new_data));
    }
    return true;
}

// Migration 40: normalMapGeneratorInvert (src/common/migrations.ts)
bool migrate_40_normal_map_generator_invert(JsonValue::Array& nodes, JsonValue::Array& /*edges*/, std::string& error) {
    for (auto& node : nodes) {
        JsonValue* data_v = node.find("data");
        const std::string& schema_id = data_v->find("schemaId")->as_string();
        if (schema_id != "chainner:image:normal_generator") {
            continue;
        }

        JsonValue* ind = require_input_data_object(*data_v, schema_id, error);
        if (!ind) return false;

        double invert = 0.0;
        if (const JsonValue* v6 = ind->find("6"); v6 && !v6->is_null()) {
            invert = js_to_number(*v6);
        }
        ind->erase("6");

        const uint32_t bits = js_to_uint32(invert);
        ind->set("17", ((bits & 1u) != 0u) ? 1 : 0);
        ind->set("18", ((bits & 2u) != 0u) ? 1 : 0);
    }
    return true;
}

// Migration 41: saveVideoInputPatchMigration (src/common/migrations.ts)
bool migrate_41_save_video_input_patch(JsonValue::Array& nodes, JsonValue::Array& edges, std::string& error) {
    std::unordered_set<std::string> muted_save_video_ids;

    for (auto& node : nodes) {
        JsonValue* data_v = node.find("data");
        const std::string& schema_id = data_v->find("schemaId")->as_string();
        if (schema_id != "chainner:image:save_video") {
            continue;
        }

        JsonValue* ind = require_input_data_object(*data_v, schema_id, error);
        if (!ind) return false;

        if (const JsonValue* v10 = ind->find("10"); v10 && v10->is_string() && v10->as_string() == "none") {
            ind->set("10", "auto");
            muted_save_video_ids.insert(node.find("id")->as_string());
        }
    }

    if (muted_save_video_ids.empty()) {
        return true;
    }

    // AudioSettings.NONE was replaced by disconnecting the optional AudioStream input (15).
    JsonValue::Array kept_edges;
    kept_edges.reserve(edges.size());
    for (auto& edge : edges) {
        const JsonValue* tgt_v = edge.find("target");
        const JsonValue* th_v = edge.find("targetHandle");
        if (tgt_v && tgt_v->is_string() && muted_save_video_ids.contains(tgt_v->as_string())
            && th_v && th_v->is_string() && !th_v->as_string().empty()) {
            if (const auto parsed = parse_edge_handle(th_v->as_string()); parsed.has_value() && parsed->port_id == 15) {
                continue;
            }
        }
        kept_edges.push_back(std::move(edge));
    }
    edges = std::move(kept_edges);
    return true;
}

// Migration 42: saveVideoAdvancedModeMigration (src/common/migrations.ts)
bool migrate_42_save_video_advanced_mode(
    JsonValue::Array& nodes,
    JsonValue::Array& /*edges*/,
    std::string& error,
    bool& requires_view_only
) {
    for (auto& node : nodes) {
        JsonValue* data_v = node.find("data");
        const std::string& schema_id = data_v->find("schemaId")->as_string();
        if (schema_id != "chainner:image:save_video") {
            continue;
        }

        JsonValue* ind = require_input_data_object(*data_v, schema_id, error);
        if (!ind) return false;

        // Older editors could keep the text at 13 after migration 39. Move it out of
        // the executable inputs when the removed checkbox was explicitly off.
        if (const JsonValue* v12 = ind->find("12"); v12 && !js_to_boolean(*v12)) {
            if (!preserve_disabled_ffmpeg_parameters(*ind, ind->find("13"), error)) {
                requires_view_only = true;
                return false;
            }
            ind->erase("13");
        }
        ind->set("16", 1);
    }
    return true;
}

// Migration 43: newIteratorToGenerator (src/common/migrations.ts)
bool migrate_43_new_iterator_to_generator(JsonValue::Array& nodes, JsonValue::Array& /*edges*/, std::string& /*error*/) {
    for (auto& node : nodes) {
        if (const JsonValue* type_v = node.find("type"); type_v && type_v->is_string() && type_v->as_string() == "newIterator") {
            node.set("type", "generator");
        }
    }
    return true;
}

// Migration 44: splitLoadImagePairs (src/common/migrations.ts)
bool migrate_44_split_load_image_pairs(JsonValue::Array& nodes, JsonValue::Array& edges, std::string& error) {
    JsonValue::Array new_nodes;
    JsonValue::Array new_edges;

    auto rewire_source_edge = [&](JsonValue& edge, const std::string& old_id, const std::string& node_a_id, const std::string& node_b_id) -> bool {
        const JsonValue* src_v = edge.find("source");
        if (!src_v || !src_v->is_string() || src_v->as_string() != old_id) {
            return true;
        }
        const JsonValue* sh_v = edge.find("sourceHandle");
        if (!sh_v || !sh_v->is_string() || sh_v->as_string().empty()) {
            error = "load_image_pairs node has an outgoing connection without a valid sourceHandle";
            return false;
        }
        const auto parsed = parse_edge_handle(sh_v->as_string());
        if (!parsed.has_value()) {
            error = "load_image_pairs node has an unparseable outgoing sourceHandle";
            return false;
        }
        const int out_id = parsed->port_id;
        if (out_id == 0 || out_id == 2 || out_id == 4 || out_id == 6) {
            edge.set("source", node_a_id);
            edge.set("sourceHandle", node_a_id + "-" + std::to_string(out_id / 2));
            return true;
        }
        if (out_id == 1 || out_id == 3 || out_id == 5 || out_id == 7) {
            edge.set("source", node_b_id);
            edge.set("sourceHandle", node_b_id + "-" + std::to_string((out_id - 1) / 2));
            return true;
        }
        if (out_id == 8) {
            // A and B iterate in lockstep; A's index output replaces output 8.
            edge.set("source", node_a_id);
            edge.set("sourceHandle", node_a_id + "-4");
            return true;
        }
        error = "load_image_pairs node has an unsupported outgoing output port " + std::to_string(out_id);
        return false;
    };

    for (auto& node : nodes) {
        JsonValue* data_v = node.find("data");
        const std::string& schema_id = data_v->find("schemaId")->as_string();
        if (schema_id != "chainner:image:load_image_pairs") {
            continue;
        }

        const std::string node_id = node.find("id")->as_string();
        JsonValue* ind = require_input_data_object(*data_v, schema_id, error);
        if (!ind) return false;

        const JsonValue* pos_v = node.find("position");
        if (!pos_v || !pos_v->is_object()) {
            error = "load_image_pairs node is missing a valid position object";
            return false;
        }
        const JsonValue* px_v = pos_v->find("x");
        const JsonValue* py_v = pos_v->find("y");
        if (!is_finite_number(px_v) || !is_finite_number(py_v)) {
            error = "load_image_pairs node has non-finite or missing position coordinates";
            return false;
        }
        const double px = px_v->as_number();
        const double py = py_v->as_number();

        std::string base_name = "Load Images";
        if (const JsonValue* nn = data_v->find("nodeName"); nn && !nn->is_null()) {
            base_name = js_to_string(*nn);
        }

        const std::string node_a_id = derive_unique_id(node_id + "A");
        JsonValue node_a_input = JsonValue::make_object();
        copy_if_present(node_a_input, "0", *ind, "0");
        node_a_input.set("1", false);
        node_a_input.set("2", true);
        node_a_input.set("3", "**/*");
        copy_if_present(node_a_input, "4", *ind, "2");
        copy_if_present(node_a_input, "5", *ind, "3");
        copy_if_present(node_a_input, "6", *ind, "4");

        JsonValue node_a = node;
        node_a.set("id", node_a_id);
        {
            JsonValue pos_a = JsonValue::make_object();
            pos_a.set("x", px);
            pos_a.set("y", py - 250.0);
            node_a.set("position", std::move(pos_a));
        }
        {
            JsonValue data_a = *data_v;
            data_a.set("id", node_a_id);
            data_a.set("schemaId", "chainner:image:load_images");
            data_a.set("inputData", std::move(node_a_input));
            data_a.set("nodeName", base_name + " A");
            node_a.set("data", std::move(data_a));
        }

        const std::string node_b_id = derive_unique_id(node_id + "B");
        JsonValue node_b_input = JsonValue::make_object();
        copy_if_present(node_b_input, "0", *ind, "1");
        node_b_input.set("1", false);
        node_b_input.set("2", true);
        node_b_input.set("3", "**/*");
        copy_if_present(node_b_input, "4", *ind, "2");
        copy_if_present(node_b_input, "5", *ind, "3");
        copy_if_present(node_b_input, "6", *ind, "4");

        JsonValue node_b = node;
        node_b.set("id", node_b_id);
        {
            JsonValue pos_b = JsonValue::make_object();
            pos_b.set("x", px);
            pos_b.set("y", py + 250.0);
            node_b.set("position", std::move(pos_b));
        }
        {
            JsonValue data_b = *data_v;
            data_b.set("id", node_b_id);
            data_b.set("schemaId", "chainner:image:load_images");
            data_b.set("inputData", std::move(node_b_input));
            data_b.set("nodeName", base_name + " B");
            node_b.set("data", std::move(data_b));
        }

        new_nodes.push_back(std::move(node_a));
        new_nodes.push_back(std::move(node_b));

        for (auto& edge : edges) {
            if (!rewire_source_edge(edge, node_id, node_a_id, node_b_id)) {
                return false;
            }
        }
        for (auto& edge : new_edges) {
            if (!rewire_source_edge(edge, node_id, node_a_id, node_b_id)) {
                return false;
            }
        }

        for (auto& edge : edges) {
            const JsonValue* tgt_v = edge.find("target");
            if (!tgt_v || !tgt_v->is_string() || tgt_v->as_string() != node_id) {
                continue;
            }
            const JsonValue* th_v = edge.find("targetHandle");
            if (!th_v || !th_v->is_string() || th_v->as_string().empty()) {
                error = "load_image_pairs node has an incoming connection without a valid targetHandle";
                return false;
            }
            const auto parsed = parse_edge_handle(th_v->as_string());
            if (!parsed.has_value()) {
                error = "load_image_pairs node has an unparseable incoming targetHandle";
                return false;
            }
            const int in_id = parsed->port_id;
            if (in_id == 0) {
                edge.set("target", node_a_id);
                edge.set("targetHandle", node_a_id + "-0");
            } else if (in_id == 1) {
                edge.set("target", node_b_id);
                edge.set("targetHandle", node_b_id + "-0");
            } else if (in_id == 3) {
                const JsonValue* eid_v = edge.find("id");
                if (!eid_v || !eid_v->is_string()) {
                    error = "load_image_pairs limit connection is missing a valid edge id";
                    return false;
                }
                const std::string orig_edge_id = eid_v->as_string();
                edge.set("target", node_a_id);
                edge.set("targetHandle", node_a_id + "-5");

                JsonValue cloned = edge;
                cloned.set("id", derive_unique_id(orig_edge_id));
                cloned.set("target", node_b_id);
                cloned.set("targetHandle", node_b_id + "-5");
                new_edges.push_back(std::move(cloned));
            } else {
                error = "load_image_pairs node has an unsupported incoming input port " + std::to_string(in_id);
                return false;
            }
        }
    }

    if (new_nodes.empty()) {
        return true;
    }

    JsonValue::Array filtered_nodes;
    filtered_nodes.reserve(nodes.size() + new_nodes.size());
    for (auto& node : nodes) {
        if (node.find("data")->find("schemaId")->as_string() != "chainner:image:load_image_pairs") {
            filtered_nodes.push_back(std::move(node));
        }
    }
    for (auto& nn : new_nodes) {
        filtered_nodes.push_back(std::move(nn));
    }
    nodes = std::move(filtered_nodes);

    edges.reserve(edges.size() + new_edges.size());
    for (auto& ne : new_edges) {
        edges.push_back(std::move(ne));
    }
    return true;
}

// Migration 45: loadVideoFrames (src/common/migrations.ts)
bool migrate_45_load_video_frames(JsonValue::Array& nodes, JsonValue::Array& edges, std::string& error) {
    std::unordered_set<std::string> load_video_ids;

    for (auto& node : nodes) {
        JsonValue* data_v = node.find("data");
        const std::string& schema_id = data_v->find("schemaId")->as_string();
        if (schema_id != "chainner:image:load_video") {
            continue;
        }

        load_video_ids.insert(node.find("id")->as_string());
        JsonValue* ind = require_input_data_object(*data_v, schema_id, error);
        if (!ind) return false;

        double raw_use_limit = 0.0;
        if (const JsonValue* v1 = ind->find("1"); v1 && !v1->is_null()) {
            raw_use_limit = js_to_number(*v1);
        }
        const bool use_limit = js_to_boolean_number(raw_use_limit);

        if (use_limit) {
            ind->set("10", "range");
            ind->set("11", 0);
            double limit = 10.0;
            if (const JsonValue* v2 = ind->find("2"); v2 && !v2->is_null()) {
                limit = js_to_number(*v2);
            }
            const double out_frame = limit - 1.0;
            if (std::isfinite(out_frame)) {
                ind->set("12", out_frame);
            } else {
                ind->set("12", nullptr);
            }
        } else {
            ind->set("10", "all");
        }
        ind->erase("1");
        ind->erase("2");
    }

    if (load_video_ids.empty()) {
        return true;
    }

    JsonValue::Array kept_edges;
    kept_edges.reserve(edges.size());
    for (auto& edge : edges) {
        const JsonValue* tgt_v = edge.find("target");
        const JsonValue* th_v = edge.find("targetHandle");
        if (tgt_v && tgt_v->is_string() && load_video_ids.contains(tgt_v->as_string())
            && th_v && th_v->is_string() && !th_v->as_string().empty()) {
            if (const auto parsed = parse_edge_handle(th_v->as_string()); parsed.has_value()) {
                if (parsed->port_id == 1 || parsed->port_id == 2) {
                    continue; // Limit / Use Limit inputs were removed.
                }
            }
        }
        kept_edges.push_back(std::move(edge));
    }
    edges = std::move(kept_edges);
    return true;
}

// Migration 46: convertToOnnxMixedTypes (src/common/migrations.ts)
bool migrate_46_convert_to_onnx_mixed_types(JsonValue::Array& nodes, JsonValue::Array& edges, std::string& error) {
    std::unordered_set<std::string> convert_ids;

    for (auto& node : nodes) {
        JsonValue* data_v = node.find("data");
        const std::string& schema_id = data_v->find("schemaId")->as_string();
        if (schema_id != "chainner:pytorch:convert_to_onnx") {
            continue;
        }

        convert_ids.insert(node.find("id")->as_string());
        JsonValue* ind = require_input_data_object(*data_v, schema_id, error);
        if (!ind) return false;

        if (const JsonValue* v1 = ind->find("1")) {
            const double dt = js_to_number(*v1);
            if (dt > 1.0) {
                ind->set("1", 0);
            }
        }
        ind->erase("7");
    }

    if (convert_ids.empty()) {
        return true;
    }

    JsonValue::Array kept_edges;
    kept_edges.reserve(edges.size());
    for (auto& edge : edges) {
        const JsonValue* tgt_v = edge.find("target");
        const JsonValue* th_v = edge.find("targetHandle");
        if (tgt_v && tgt_v->is_string() && convert_ids.contains(tgt_v->as_string())
            && th_v && th_v->is_string() && !th_v->as_string().empty()) {
            if (const auto parsed = parse_edge_handle(th_v->as_string()); parsed.has_value()) {
                if (parsed->port_id == 7) {
                    continue; // Calibration Image input was removed.
                }
            }
        }
        kept_edges.push_back(std::move(edge));
    }
    edges = std::move(kept_edges);
    return true;
}

template <bool (*Fn)(JsonValue::Array&, JsonValue::Array&, std::string&)>
bool adapt_migration(
    JsonValue::Array& nodes,
    JsonValue::Array& edges,
    std::string& error,
    bool& /*requires_view_only*/
) {
    return Fn(nodes, edges, error);
}

} // namespace

namespace migration_detail {

double number(const JsonValue* value) noexcept {
    return value ? js_to_number(*value) : std::numeric_limits<double>::quiet_NaN();
}

std::string scalar_string(const JsonValue* value) {
    return value ? js_to_string(*value) : "undefined";
}

} // namespace migration_detail

std::optional<int> parse_migration_version(const JsonValue& value) noexcept {
    if (!value.is_number()) {
        return std::nullopt;
    }
    const double d = value.as_number();
    if (!std::isfinite(d)) {
        return std::nullopt;
    }
    if (std::trunc(d) != d) {
        return std::nullopt;
    }
    if (d < 0.0 || d > static_cast<double>(std::numeric_limits<int>::max())) {
        return std::nullopt;
    }
    return static_cast<int>(d);
}

std::string derive_unique_id(std::string_view input) {
    Sha1 sha;
    sha.update(kDeriveUniqueIdNamespace.data(), kDeriveUniqueIdNamespace.size());
    if (!input.empty()) {
        sha.update(reinterpret_cast<const uint8_t*>(input.data()), input.size());
    }
    std::array<uint8_t, 20> digest = sha.finalize();

    // RFC 4122 UUIDv5 version (5) and variant (10xxxxxx) bits.
    digest[6] = static_cast<uint8_t>((digest[6] & 0x0Fu) | 0x50u);
    digest[8] = static_cast<uint8_t>((digest[8] & 0x3Fu) | 0x80u);

    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.reserve(36);
    for (size_t i = 0; i < 16; ++i) {
        if (i == 4 || i == 6 || i == 8 || i == 10) {
            out.push_back('-');
        }
        out.push_back(kHex[(digest[i] >> 4u) & 0x0Fu]);
        out.push_back(kHex[digest[i] & 0x0Fu]);
    }
    return out;
}

std::string_view trim_ecmascript_whitespace(std::string_view s) noexcept {
    while (!s.empty()) {
        const unsigned char c = static_cast<unsigned char>(s.front());
        if (is_ascii_js_ws(c)) {
            s.remove_prefix(1);
        } else if (s.size() >= 2 && c == 0xC2u && static_cast<unsigned char>(s[1]) == 0xA0u) {
            s.remove_prefix(2); // U+00A0 NBSP
        } else if (s.size() >= 3
                   && is_ecmascript_ws_3byte(
                       c,
                       static_cast<unsigned char>(s[1]),
                       static_cast<unsigned char>(s[2]))) {
            s.remove_prefix(3);
        } else {
            break;
        }
    }
    while (!s.empty()) {
        const unsigned char c = static_cast<unsigned char>(s.back());
        if (is_ascii_js_ws(c)) {
            s.remove_suffix(1);
        } else if (s.size() >= 2
                   && static_cast<unsigned char>(s[s.size() - 2]) == 0xC2u
                   && c == 0xA0u) {
            s.remove_suffix(2);
        } else if (s.size() >= 3
                   && is_ecmascript_ws_3byte(
                       static_cast<unsigned char>(s[s.size() - 3]),
                       static_cast<unsigned char>(s[s.size() - 2]),
                       c)) {
            s.remove_suffix(3);
        } else {
            break;
        }
    }
    return s;
}

double ecmascript_string_to_number(std::string_view raw) noexcept {
    const std::string_view s = trim_ecmascript_whitespace(raw);
    if (s.empty()) {
        return 0.0;
    }
    if (s == "Infinity" || s == "+Infinity") {
        return std::numeric_limits<double>::infinity();
    }
    if (s == "-Infinity") {
        return -std::numeric_limits<double>::infinity();
    }

    // ES6+ unsigned binary, octal, and hex integer literals (no leading sign allowed).
    if (s.size() >= 2 && s[0] == '0') {
        const char p = s[1];
        if (p == 'b' || p == 'B' || p == 'o' || p == 'O' || p == 'x' || p == 'X') {
            if (s.size() == 2) {
                return std::numeric_limits<double>::quiet_NaN();
            }
            const double base = (p == 'b' || p == 'B') ? 2.0 : ((p == 'o' || p == 'O') ? 8.0 : 16.0);
            double acc = 0.0;
            for (size_t i = 2; i < s.size(); ++i) {
                const char ch = s[i];
                int d = -1;
                if (ch >= '0' && ch <= '9') d = ch - '0';
                else if (ch >= 'a' && ch <= 'f') d = 10 + (ch - 'a');
                else if (ch >= 'A' && ch <= 'F') d = 10 + (ch - 'A');
                if (d < 0 || static_cast<double>(d) >= base) {
                    return std::numeric_limits<double>::quiet_NaN();
                }
                acc = acc * base + static_cast<double>(d);
            }
            return acc;
        }
    }

    // StrDecimalLiteral: [+-]? (Digits ('.' Digits*)? | '.' Digits+) ([eE] [+-]? Digits+)?
    size_t pos = 0;
    bool leading_plus = false;
    if (s[pos] == '+') {
        leading_plus = true;
        ++pos;
    } else if (s[pos] == '-') {
        ++pos;
    }

    bool has_digits = false;
    while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') {
        has_digits = true;
        ++pos;
    }
    if (pos < s.size() && s[pos] == '.') {
        ++pos;
        while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') {
            has_digits = true;
            ++pos;
        }
    }
    if (!has_digits) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (pos < s.size() && (s[pos] == 'e' || s[pos] == 'E')) {
        ++pos;
        if (pos < s.size() && (s[pos] == '+' || s[pos] == '-')) {
            ++pos;
        }
        bool has_exp = false;
        while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') {
            has_exp = true;
            ++pos;
        }
        if (!has_exp) {
            return std::numeric_limits<double>::quiet_NaN();
        }
    }
    if (pos != s.size()) {
        return std::numeric_limits<double>::quiet_NaN();
    }

    // std::from_chars rejects a leading '+'; skip it when present.
    const char* first = s.data() + (leading_plus ? 1 : 0);
    const char* last = s.data() + s.size();
    double value = 0.0;
    const auto res = std::from_chars(first, last, value);
    if (res.ec == std::errc{} && res.ptr == last) {
        return value;
    }

    // Fallback for overflow/subnormal exponents (e.g. 1e500 -> Inf, 1e-500 -> 0).
    std::string tmp(first, last);
    char* endp = nullptr;
    value = std::strtod(tmp.c_str(), &endp);
    if (!endp || endp != tmp.c_str() + tmp.size()) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    return value;
}

ChnMigrationResult migrate_chn_content(JsonValue& content, int from_migration) {
    if (from_migration < 0 || from_migration > kTargetMigration) {
        return {
            false,
            from_migration,
            "migration " + std::to_string(from_migration) + " is outside supported native migration range "
                + "0.." + std::to_string(kTargetMigration),
            false
        };
    }

    if (!content.is_object()) {
        return {false, from_migration, "it holds no chain", false};
    }
    // Keep both schema introduction and the modern transformations on one unpublished copy.
    JsonValue staged;
    JsonValue& working = from_migration == kTargetMigration ? content : staged;
    if (from_migration != kTargetMigration) staged = content;
    std::string error;
    if (!migration_detail::migrate_pre_schema_chain(working, from_migration, error)) {
        return {false, from_migration, std::move(error), true};
    }
    JsonValue* nodes_v = working.find("nodes");
    if (!nodes_v || !nodes_v->is_array()) {
        return {false, from_migration, "it has no list of nodes", false};
    }
    JsonValue* edges_v = working.find("edges");
    if (!edges_v || !edges_v->is_array()) {
        return {false, from_migration, "it has no list of connections", false};
    }

    const JsonValue::Array& nodes = nodes_v->as_array();
    for (size_t i = 0; i < nodes.size(); ++i) {
        const JsonValue& nj = nodes[i];
        if (!nj.is_object()) {
            return {false, from_migration, "its node " + std::to_string(i + 1) + " has no id or node type", false};
        }
        const JsonValue* id_v = nj.find("id");
        const JsonValue* data_v = nj.find("data");
        if (!id_v || !id_v->is_string() || !data_v || !data_v->is_object()) {
            return {false, from_migration, "its node " + std::to_string(i + 1) + " has no id or node type", false};
        }
        const JsonValue* sid_v = data_v->find("schemaId");
        if (!sid_v || !sid_v->is_string()) {
            return {false, from_migration, "its node " + std::to_string(i + 1) + " has no id or node type", false};
        }
    }

    const JsonValue::Array& edges = edges_v->as_array();
    for (size_t i = 0; i < edges.size(); ++i) {
        if (!edges[i].is_object()) {
            return {false, from_migration, "its connection " + std::to_string(i + 1) + " is not a connection", false};
        }
    }

    if (from_migration == kTargetMigration) {
        return {true, kTargetMigration, {}, false};
    }

    using MigrationFn = bool (*)(JsonValue::Array&, JsonValue::Array&, std::string&, bool&);
    static constexpr MigrationFn kModernMigrations[] = {
        &adapt_migration<&migrate_31_save_image_webp_lossless>,
        &adapt_migration<&migrate_32_unified_crop>,
        &migrate_33_write_output_frame,
        &adapt_migration<&migrate_34_separate_node_width_and_input_height>,
        &migrate_35_old_to_new_iterators,
        &adapt_migration<&migrate_36_remove_z_indexes>,
        &adapt_migration<&migrate_37_create_border_edges_tile_fill_to_pad>,
        &adapt_migration<&migrate_38_unified_resize_node>,
        &migrate_39_save_video_input_pr2514,
        &adapt_migration<&migrate_40_normal_map_generator_invert>,
        &adapt_migration<&migrate_41_save_video_input_patch>,
        &migrate_42_save_video_advanced_mode,
        &adapt_migration<&migrate_43_new_iterator_to_generator>,
        &adapt_migration<&migrate_44_split_load_image_pairs>,
        &adapt_migration<&migrate_45_load_video_frames>,
        &adapt_migration<&migrate_46_convert_to_onnx_mixed_types>,
    };
    static_assert(
        kMinSupportedModernMigration + static_cast<int>(std::size(kModernMigrations)) == kTargetMigration,
        "Modern migration table must cover indices [31..46] into 47"
    );

    auto& staged_nodes = nodes_v->as_array();
    auto& staged_edges = edges_v->as_array();
    if (!migration_detail::migrate_early_modern_chain(staged_nodes, staged_edges, from_migration, error)) {
        return {false, from_migration, std::move(error), true};
    }
    bool requires_view_only = false;
    for (int idx = std::max(from_migration, kMinSupportedModernMigration); idx < kTargetMigration; ++idx) {
        const size_t table_idx = static_cast<size_t>(idx - kMinSupportedModernMigration);
        if (!kModernMigrations[table_idx](staged_nodes, staged_edges, error, requires_view_only)) {
            return {false, from_migration, std::move(error), requires_view_only};
        }
    }

    content = std::move(staged);
    return {true, kTargetMigration, {}, false};
}

} // namespace cn::app

#include "core/input_override.hpp"

#include "core/graph_store.hpp"
#include "core/schema_catalog.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <fstream>
#include <iterator>
#include <optional>
#include <utility>

namespace cn::app {

namespace {

constexpr size_t kNodeIdLength = 36;

std::string path_to_utf8(const std::filesystem::path& p) {
    const auto u8 = p.u8string();
    return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
}

struct ParsedOverrideId {
    std::string node_id;
    std::optional<int> input_id; // nullopt when the digits do not fit an input id
    std::string input_text;      // the input id as the message shows it
};

// "#<36 characters of a-f, 0-9 and ->:<digits>", the form "Copy Input Override Id" produces.
std::optional<ParsedOverrideId> parse_override_id(std::string_view id) {
    if (id.size() < kNodeIdLength + 3 || id[0] != '#' || id[kNodeIdLength + 1] != ':') return std::nullopt;
    const std::string_view node = id.substr(1, kNodeIdLength);
    const std::string_view digits = id.substr(kNodeIdLength + 2);
    const bool node_ok = std::ranges::all_of(node, [](char c) {
        return (c >= 'a' && c <= 'f') || (c >= '0' && c <= '9') || c == '-';
    });
    const bool digits_ok = std::ranges::all_of(digits, [](char c) { return c >= '0' && c <= '9'; });
    if (!node_ok || !digits_ok) return std::nullopt;
    ParsedOverrideId parsed{std::string(node), std::nullopt, {}};
    int value = 0;
    const auto [end, ec] = std::from_chars(digits.data(), digits.data() + digits.size(), value);
    if (ec == std::errc{} && end == digits.data() + digits.size()) {
        parsed.input_id = value;
        parsed.input_text = std::to_string(value);
    } else {
        const size_t first = digits.find_first_not_of('0');
        parsed.input_text = first == std::string_view::npos ? std::string("0") : std::string(digits.substr(first));
    }
    return parsed;
}

// Node's path.extname, lower-cased: from the last '.' of the last path part, unless that part starts with it.
std::string lower_extension(std::string_view value) {
    const size_t slash = value.find_last_of("/\\");
    const std::string_view base = slash == std::string_view::npos ? value : value.substr(slash + 1);
    const size_t dot = base.find_last_of('.');
    if (dot == std::string_view::npos || dot == 0) return {};
    std::string ext(base.substr(dot));
    std::ranges::transform(ext, ext.begin(), [](char c) {
        return c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : c;
    });
    return ext;
}

std::string join_english_or(const std::vector<std::string>& list) {
    if (list.size() == 1) return list[0];
    if (list.size() == 2) return list[0] + " or " + list[1];
    std::string out;
    for (size_t i = 0; i + 1 < list.size(); ++i) out += list[i] + ", ";
    return out + "or " + list.back();
}

// JavaScript's string length: UTF-16 code units of the UTF-8 text.
size_t utf16_length(std::string_view text) {
    size_t units = 0;
    for (const char c : text) {
        const auto byte = static_cast<unsigned char>(c);
        if ((byte & 0xC0u) != 0x80u) units += byte >= 0xF0u ? 2u : 1u;
    }
    return units;
}

// Checks one override as applyOverrides' assignInput did and gives the value to send.
std::optional<JsonValue> check_override(
    const NodeRecord& node, const InputSchema& input, const std::string& input_text, const JsonValue& value,
    const std::filesystem::path& caller_dir, std::string& error
) {
    if (value.is_null()) {
        if (!input.optional) {
            error = "The input with id " + input_text + " on node " + node.id
                + " is not optional but was assigned null/undefined.";
        }
        return std::nullopt;
    }
    const std::string start = "The input with id " + input_text + " on node " + node.id + " is a " + input.kind + " input";
    if (input.kind == "directory" || input.kind == "file") {
        if (!value.is_string()) {
            error = start + ", which expects a string value.";
            return std::nullopt;
        }
        if (input.kind == "file"
            && std::ranges::find(input.filetypes, lower_extension(value.as_string())) == input.filetypes.end()) {
            error = start + ", which expects " + (input.filetypes.empty() ? std::string("no") : join_english_or(input.filetypes))
                + " files but was given " + value.as_string() + ".";
            return std::nullopt;
        }
        // the old run's backend read a relative path from the folder the run was started from; this backend runs
        // in its storage folder, so the path is made full here (a path rooted without a drive takes the folder's)
        const std::string& text = value.as_string();
        const std::filesystem::path path(std::u8string(text.begin(), text.end()));
        if (text.empty() || path.is_absolute()) return value;
        return JsonValue(path_to_utf8((caller_dir / path).lexically_normal()));
    }
    if (input.kind == "number" || input.kind == "slider" || input.kind == "video-seek") {
        if (!value.is_number()) {
            error = start + ", which expects a number value.";
            return std::nullopt;
        }
        const double number = value.as_number();
        if (!std::isfinite(number)) {
            // a number too large for a double (1e400) is read as infinity, which JavaScript names so
            error = start + ", which expects a finite number but found " + (number > 0 ? "Infinity" : "-Infinity") + ".";
        } else if (input.precision == 0 && number != std::trunc(number)) {
            error = start + ", which expects an integer found " + format_js_number(number) + ".";
        } else if (input.min_value && number < *input.min_value) {
            error = start + ", which expects a number >= " + format_js_number(*input.min_value) + " but found "
                + format_js_number(number) + ".";
        } else if (input.max_value && number > *input.max_value) {
            error = start + ", which expects a number <= " + format_js_number(*input.max_value) + " but found "
                + format_js_number(number) + ".";
        }
        return value;
    }
    if (input.kind == "text") {
        std::string text;
        if (value.is_string()) {
            text = value.as_string();
        } else if (value.is_number()) {
            text = format_js_number(value.as_number());
        } else if (value.is_bool()) {
            text = value.as_bool() ? "true" : "false";
        } else {
            error = start + ", which expects a string value.";
            return std::nullopt;
        }
        const size_t length = utf16_length(text);
        if (input.min_length && length < *input.min_length) {
            error = start + ", which expects at least " + std::to_string(*input.min_length) + " characters.";
        } else if (input.max_length && length > *input.max_length) {
            error = start + ", which expects at most " + std::to_string(*input.max_length) + " characters.";
        }
        return JsonValue(std::move(text));
    }
    error = start + ", which does not support overrides.";
    return std::nullopt;
}

} // namespace

OverrideFileResult parse_override_file_text(std::string_view text) {
    OverrideFileResult result;
    if (text.starts_with("\xEF\xBB\xBF")) text.remove_prefix(3);
    JsonParseResult parsed = parse_json(text);
    if (!parsed.ok) {
        result.error = "The override file is not valid JSON: " + parsed.error;
        return result;
    }
    if (!parsed.value.is_object()) {
        result.error = "Expected the override file to contain an object";
        return result;
    }
    result.ok = true;
    result.file = std::move(parsed.value);
    return result;
}

OverrideFileResult read_override_file(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    std::string text;
    if (in.is_open()) text.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    if (!in.is_open() || in.bad()) {
        OverrideFileResult result;
        result.error = "Unable to read the override file " + path_to_utf8(path);
        return result;
    }
    return parse_override_file_text(text);
}

InputOverridesResult resolve_input_overrides(
    const JsonValue& override_file, const ChnDocument& document, const SchemaCatalog& catalog,
    const std::filesystem::path& caller_dir
) {
    InputOverridesResult result;
    const JsonValue* inputs = override_file.find("inputs");
    // A missing "inputs", or null, false, 0 or "", has nothing to apply, as before.
    const bool nothing = !inputs || inputs->is_null() || (inputs->is_bool() && !inputs->as_bool())
        || (inputs->is_number() && inputs->as_number() == 0.0) || (inputs->is_string() && inputs->as_string().empty());
    if (nothing) {
        result.ok = true;
        return result;
    }
    if (!inputs->is_object()) {
        result.error = "Expected \"inputs\" in the override file to be an object";
        return result;
    }

    struct Pending {
        ParsedOverrideId id;
        const JsonValue* value;
    };
    std::vector<std::pair<std::string, std::vector<Pending>>> by_node;
    for (const auto& [key, value] : inputs->as_object()) {
        auto id = parse_override_id(key);
        if (!id) {
            result.error = "\"" + key + "\" is not a valid input override id.";
            return result;
        }
        auto node = std::ranges::find(by_node, id->node_id, &std::pair<std::string, std::vector<Pending>>::first);
        if (node == by_node.end()) node = by_node.insert(by_node.end(), {id->node_id, {}});
        // A second id for the same input replaces the first one's value in its place.
        auto same = std::ranges::find_if(node->second, [&](const Pending& p) { return p.id.input_text == id->input_text; });
        if (same != node->second.end()) {
            same->value = &value;
        } else {
            node->second.push_back({std::move(*id), &value});
        }
    }

    for (const NodeRecord& node : document.nodes) {
        const auto found = std::ranges::find(by_node, node.id, &std::pair<std::string, std::vector<Pending>>::first);
        if (found == by_node.end()) continue;
        const NodeSchema* schema = catalog.find(node.schema_id);
        for (const Pending& pending : found->second) {
            const InputSchema* input = schema && pending.id.input_id ? schema->find_input(*pending.id.input_id) : nullptr;
            if (!input) {
                result.error = "No input with id " + pending.id.input_text + " for node " + node.id + ".";
                return result;
            }
            std::optional<JsonValue> value =
                check_override(node, *input, pending.id.input_text, *pending.value, caller_dir, result.error);
            if (!result.error.empty()) return result;
            if (std::ranges::any_of(document.edges, [&](const EdgeRecord& edge) {
                    return edge.target == node.id && edge.target_input_id == input->id;
                })) {
                result.replaced_connections.push_back("The override of input " + pending.id.input_text + " ("
                    + input->label + ") on node " + node.id + " replaces its connection.");
            }
            result.overrides.push_back({node.id, input->id, std::move(value)});
        }
        by_node.erase(found);
    }
    for (const auto& [_, pending] : by_node) result.unused += pending.size();
    result.ok = true;
    return result;
}

} // namespace cn::app

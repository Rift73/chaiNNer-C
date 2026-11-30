#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace cn::app {

// Insertion-order-preserving RFC 8259 JSON DOM whose stringify_js() matches
// Node.js / V8 well-formed JSON.stringify() (array-index keys first in ascending
// numeric order, ECMAScript Number::toString formatting, and JS string escaping
// including escaped unpaired UTF-16 surrogates via internal WTF-8 storage).
class JsonValue {
public:
    enum class Kind : uint8_t {
        Null,
        Bool,
        Number,
        String,
        Array,
        Object,
    };

    using Array = std::vector<JsonValue>;
    using Object = std::vector<std::pair<std::string, JsonValue>>;

    JsonValue() noexcept;
    ~JsonValue();
    JsonValue(const JsonValue&);
    JsonValue(JsonValue&&) noexcept;
    JsonValue& operator=(const JsonValue&);
    JsonValue& operator=(JsonValue&&) noexcept;

    JsonValue(std::nullptr_t) noexcept : storage_(std::in_place_type<std::monostate>) {}
    JsonValue(bool b) noexcept : storage_(std::in_place_type<bool>, b) {}
    JsonValue(int n) noexcept : storage_(std::in_place_type<double>, static_cast<double>(n)) {}
    JsonValue(int64_t n) noexcept : storage_(std::in_place_type<double>, static_cast<double>(n)) {}
    JsonValue(uint32_t n) noexcept : storage_(std::in_place_type<double>, static_cast<double>(n)) {}
    JsonValue(double n) noexcept : storage_(std::in_place_type<double>, n) {}
    JsonValue(const char* s) : storage_(std::in_place_type<std::string>, s ? s : "") {}
    JsonValue(std::string s) : storage_(std::in_place_type<std::string>, std::move(s)) {}
    JsonValue(std::string_view s) : storage_(std::in_place_type<std::string>, s) {}
    JsonValue(Array arr) noexcept;
    JsonValue(Object obj) noexcept;

    static JsonValue make_array();
    static JsonValue make_object();

    Kind kind() const noexcept {
        const size_t idx = storage_.index();
        return idx <= static_cast<size_t>(Kind::Object)
            ? static_cast<Kind>(idx)
            : Kind::Null;
    }
    bool is_null() const noexcept { return kind() == Kind::Null; }
    bool is_bool() const noexcept { return std::holds_alternative<bool>(storage_); }
    bool is_number() const noexcept { return std::holds_alternative<double>(storage_); }
    bool is_string() const noexcept { return std::holds_alternative<std::string>(storage_); }
    bool is_array() const noexcept { return std::holds_alternative<Array>(storage_); }
    bool is_object() const noexcept { return std::holds_alternative<Object>(storage_); }

    bool as_bool(bool fallback = false) const noexcept {
        const bool* b = std::get_if<bool>(&storage_);
        return b ? *b : fallback;
    }
    double as_number(double fallback = 0.0) const noexcept {
        const double* n = std::get_if<double>(&storage_);
        return n ? *n : fallback;
    }
    // Safely converts finite in-range numbers in [-2^63, 2^63) to int64_t;
    // returns fallback on non-number, non-finite, underflow, or >= 2^63.
    int64_t as_int64(int64_t fallback = 0) const noexcept;

    // Const container/string accessors return a read-only empty reference on kind mismatch.
    const std::string& as_string() const noexcept;
    const Array& as_array() const noexcept;
    const Object& as_object() const noexcept;

    // Mutable accessors require matching active kind (throws std::bad_variant_access on
    // mismatch; never returns a shared mutable global).
    Array& as_array();
    Object& as_object();

    const JsonValue* find(std::string_view key) const noexcept;
    JsonValue* find(std::string_view key) noexcept;
    bool contains(std::string_view key) const noexcept { return find(key) != nullptr; }

    // Inserts or updates key in-place (preserving existing key order if already present).
    // Promotes non-object values to Object before inserting.
    JsonValue& set(std::string key, JsonValue value);
    bool erase(std::string_view key);

    // Compact JS-compatible well-formed JSON.stringify output.
    std::string stringify_js() const;
    void append_js_to(std::string& out) const;

    bool operator==(const JsonValue& rhs) const noexcept;
    bool operator!=(const JsonValue& rhs) const noexcept { return !(*this == rhs); }

private:
    using Storage = std::variant<
        std::monostate,
        bool,
        double,
        std::string,
        Array,
        Object
    >;

    Storage storage_;
};

struct JsonParseResult {
    bool ok = false;
    JsonValue value;
    std::string error;
    size_t offset = 0;
};

JsonParseResult parse_json(std::string_view text);

// Exact ECMAScript Number::toString formatting for finite IEEE-754 doubles.
std::string format_js_number(double value);

// Exact ECMAScript Number.prototype.toFixed(digits), toPrecision(precision) and toExponential(digits) for finite
// doubles (digits 0..100, precision 1..100): the exact binary value is rounded, an exact tie to the larger digits.
std::string format_js_fixed(double value, int digits);
std::string format_js_precision(double value, int precision);
std::string format_js_exponential(double value, int digits);

} // namespace cn::app

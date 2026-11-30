#include "core/navi/type.hpp"

#include "core/json.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <unordered_set>

namespace cn::app::navi {
namespace {

constexpr double infinity = std::numeric_limits<double>::infinity();
Type atom(Kind k) {
    TypeData d;
    d.kind = k;
    return Type(std::move(d));
}
Type range_value(Kind k, Range r) {
    TypeData d;
    d.kind = k;
    d.range = r;
    return Type(std::move(d));
}
std::string format(double n) {
    if (std::isnan(n)) return "nan";
    if (std::isinf(n)) return n < 0 ? "-inf" : "inf";
    return format_js_number(n);
}
std::u16string utf16(std::string_view utf8) {
    std::u16string result;
    for (size_t i = 0; i < utf8.size();) {
        const auto first = static_cast<unsigned char>(utf8[i++]);
        unsigned value = first;
        unsigned extra = 0;
        if (first >= 0xf0) { value &= 7; extra = 3; }
        else if (first >= 0xe0) { value &= 15; extra = 2; }
        else if (first >= 0xc0) { value &= 31; extra = 1; }
        while (extra-- && i < utf8.size()) value = (value << 6) | (static_cast<unsigned char>(utf8[i++]) & 63);
        if (value > 0xffff) {
            value -= 0x10000;
            result.push_back(static_cast<char16_t>(0xd800 + (value >> 10)));
            value = 0xdc00 + (value & 1023);
        }
        result.push_back(static_cast<char16_t>(value));
    }
    return result;
}
int compare_text(std::string_view a, std::string_view b) {
    if (a == b) return 0;
    const auto supplementary = [](unsigned char c) { return c >= 0xf0; };
    if (std::ranges::none_of(a, supplementary) && std::ranges::none_of(b, supplementary)) return a.compare(b);
    return utf16(a).compare(utf16(b));
}
int compare_numbers(double a, double b) {
    if (a == b) return a == 0 ? static_cast<int>(std::signbit(b)) - static_cast<int>(std::signbit(a)) : 0;
    if (std::isnan(a)) return std::isnan(b) ? 0 : 1;
    if (std::isnan(b)) return -1;
    return a < b ? -1 : 1;
}
int compare_descriptors(const Descriptor& a, const Descriptor& b) {
    if (a.fields.size() != b.fields.size()) return a.fields.size() < b.fields.size() ? -1 : 1;
    return compare_text(a.name, b.name);
}
template<class T, class Compare>
int compare_lists(const std::vector<T>& a, const std::vector<T>& b, Compare compare) {
    if (a.size() != b.size()) return a.size() < b.size() ? -1 : 1;
    for (size_t i = 0; i < a.size(); ++i) {
        if (int c = compare(a[i], b[i])) return c;
    }
    return 0;
}
int compare_struct_descriptors(const Type& a, const Type& b) {
    return compare_descriptors(*a->descriptor, *b->descriptor);
}
// JavaScript Sets iterate in insertion order for display. Type IDs and comparisons use canonical order.
template<class T, class Compare>
std::vector<T> canonical_exclusions(std::vector<T> values, Compare compare) {
    std::ranges::stable_sort(values, [&](const T& a, const T& b) { return compare(a, b) < 0; });
    return values;
}
int compare_types(const Type& a, const Type& b) {
    if (is_numeric(a) && is_numeric(b)) {
        if (int c = compare_numbers(a->range.min, b->range.min)) return c;
    }
    if (a.kind() != b.kind()) return a.kind() < b.kind() ? -1 : 1;
    if (is_numeric(a)) {
        if (int c = compare_numbers(a->range.max, b->range.max)) return c;
        const auto bounds = [](Range r) { return static_cast<int>(r.open_min) + 2 * static_cast<int>(r.open_max); };
        return bounds(a->range) - bounds(b->range);
    }
    if (a.kind() == Kind::StringLiteral) return compare_text(a->text, b->text);
    if (a.kind() == Kind::ExceptStrings)
        return compare_lists(canonical_exclusions(a->strings, compare_text),
                             canonical_exclusions(b->strings, compare_text), compare_text);
    if (a.kind() == Kind::ExceptStructs)
        return compare_lists(canonical_exclusions(a->items, compare_struct_descriptors),
                             canonical_exclusions(b->items, compare_struct_descriptors), compare_struct_descriptors);
    if (a.kind() == Kind::Instance && a->descriptor != b->descriptor)
        return compare_descriptors(*a->descriptor, *b->descriptor);
    return compare_lists(a->items, b->items, compare_types);
}
bool excludes(const Type& set, const Type& s) {
    return std::ranges::any_of(set->items, [&](const Type& v) { return v->descriptor == s->descriptor; });
}
bool excludes(const Type& set, const std::string& s) {
    return std::ranges::find(set->strings, s) != set->strings.end();
}
Type merge_strings(const Type& a, const Type& b) {
    if (a.kind() == Kind::String || b.kind() == Kind::String) return string();
    if (a.kind() == Kind::ExceptStrings) {
        std::vector<std::string> remaining;
        for (const auto& s : a->strings) {
            if (b.kind() == Kind::StringLiteral ? s != b->text : excludes(b, s)) remaining.push_back(s);
        }
        if (remaining.size() == a->strings.size()) return a;
        if (b.kind() == Kind::ExceptStrings && remaining.size() == b->strings.size()) return b;
        return except_strings(std::move(remaining));
    }
    if (b.kind() == Kind::ExceptStrings) return merge_strings(b, a);
    return a->text == b->text ? a : Type{};
}
Type merge_structs(const Type& a, const Type& b) {
    if (a.kind() == Kind::Struct || b.kind() == Kind::Struct) return any_struct();
    if (a.kind() == Kind::ExceptStructs) {
        if (b.kind() == Kind::Instance && excludes(a, b) && !equal(b, instance(b->descriptor))) return {};
        std::vector<Type> remaining;
        for (const auto& s : a->items) {
            if (b.kind() == Kind::Instance ? s->descriptor != b->descriptor : excludes(b, s)) remaining.push_back(s);
        }
        if (remaining.size() == a->items.size()) return a;
        if (b.kind() == Kind::ExceptStructs && remaining.size() == b->items.size()) return b;
        return except_structs(std::move(remaining));
    }
    if (b.kind() == Kind::ExceptStructs) return merge_structs(b, a);
    if (a->descriptor != b->descriptor) return {};
    std::vector<Type> fields;
    for (size_t i = 0; i < a->items.size(); ++i) fields.push_back(unite(a->items[i], b->items[i]));
    return instance(a->descriptor, std::move(fields));
}
std::optional<std::vector<Type>> merge(const Type& a, const Type& b) {
    if (a.operator->() == b.operator->()) return std::vector<Type>{a};
    if (is_numeric(a) && is_numeric(b)) return merge_numbers(a, b);
    Type result;
    if (is_string(a) && is_string(b)) result = merge_strings(a, b);
    else if (!is_numeric(a) && !is_numeric(b) && !is_string(a) && !is_string(b)) result = merge_structs(a, b);
    if (result.kind() == Kind::Never) return {};
    return std::vector<Type>{std::move(result)};
}
void insert_member(std::vector<Type>& set, Type member) {
    for (size_t i = 0; i < set.size();) {
        auto combined = merge(set[i], member);
        if (!combined) { ++i; continue; }
        set.erase(set.begin() + static_cast<std::ptrdiff_t>(i));
        member = combined->front();
        for (size_t j = 1; j < combined->size(); ++j) insert_member(set, (*combined)[j]);
        i = 0;
    }
    set.push_back(std::move(member));
}
Type subtract_instances(const Type& a, const Type& b) {
    if (a->descriptor != b->descriptor) return a;
    size_t differing = a->items.size();
    for (size_t i = 0; i < a->items.size(); ++i) {
        if (is_subset(a->items[i], b->items[i])) continue;
        if (differing != a->items.size()) return a;
        differing = i;
    }
    if (differing == a->items.size()) return {};
    auto fields = a->items;
    fields[differing] = without(fields[differing], b->items[differing]);
    return instance(a->descriptor, std::move(fields));
}
} // namespace

Type::Type(TypeData data) : data_(std::make_shared<const TypeData>(std::move(data))) {}
const TypeData* Type::operator->() const noexcept {
    static const TypeData empty;
    return data_ ? data_.get() : &empty;
}
Kind Type::kind() const noexcept { return operator->()->kind; }
Type any() { static const Type v = atom(Kind::Any); return v; }
Type number() { static const Type v = range_value(Kind::Number, {-infinity, infinity}); return v; }
Type string() { static const Type v = atom(Kind::String); return v; }
Type any_struct() { static const Type v = atom(Kind::Struct); return v; }
Type literal(double value) { return range_value(Kind::NumberLiteral, {value, value}); }
Type literal(std::string value) {
    TypeData d;
    d.kind = Kind::StringLiteral;
    d.text = std::move(value);
    return Type(std::move(d));
}
Type interval(double min, double max, bool open_min, bool open_max) {
    if (std::isnan(min) || std::isnan(max) || min > max) throw std::invalid_argument("Invalid interval");
    if (min == max) return open_min || open_max ? Type{} : literal(min);
    if (open_min && open_max && min + 1 == max && std::isfinite(min) && std::trunc(min) == min)
        return non_int_interval(min, max);
    return range_value(Kind::Interval, {min, max, open_min, open_max});
}
Type int_interval(double min, double max) {
    if (!(min <= max) || std::trunc(min) != min || std::trunc(max) != max || min == infinity || max == -infinity)
        throw std::invalid_argument("Invalid integer interval");
    if (min == max) return literal(min);
    return range_value(Kind::IntInterval, {min, max, !std::isfinite(min), !std::isfinite(max)});
}
Type non_int_interval(double min, double max) {
    if (min == max) return {};
    if (!(min < max) || std::trunc(min) != min || std::trunc(max) != max)
        throw std::invalid_argument("Invalid non-integer interval");
    return range_value(Kind::NonIntInterval, {min, max, true, true});
}
Type instance(DescriptorPtr descriptor, std::vector<Type> fields) {
    if (!descriptor || fields.size() != descriptor->fields.size()) throw std::invalid_argument("Invalid struct fields");
    if (std::ranges::any_of(fields, [](const Type& t) { return t.kind() == Kind::Never; })) return {};
    TypeData d;
    d.kind = Kind::Instance;
    d.descriptor = std::move(descriptor);
    d.items = std::move(fields);
    return Type(std::move(d));
}
Type instance(DescriptorPtr descriptor) {
    std::vector<Type> fields;
    for (const auto& f : descriptor->fields) fields.push_back(f.type);
    return instance(std::move(descriptor), std::move(fields));
}
Type except_strings(std::vector<std::string> values) {
    if (values.empty()) return string();
    std::unordered_set<std::string> seen;
    std::erase_if(values, [&](const std::string& value) { return !seen.insert(value).second; });
    TypeData d;
    d.kind = Kind::ExceptStrings;
    d.strings = std::move(values);
    return Type(std::move(d));
}
Type except_structs(std::vector<Type> defaults) {
    if (defaults.empty()) return any_struct();
    std::unordered_set<const Descriptor*> seen;
    std::erase_if(defaults, [&](const Type& value) { return !seen.insert(value->descriptor.get()).second; });
    TypeData d;
    d.kind = Kind::ExceptStructs;
    d.items = std::move(defaults);
    return Type(std::move(d));
}
std::optional<Type> field(const Type& value, std::string_view name) {
    if (value.kind() != Kind::Instance) return {};
    for (size_t i = 0; i < value->items.size(); ++i)
        if (value->descriptor->fields[i].name == name) return value->items[i];
    return {};
}
bool is_numeric(const Type& v) noexcept { return v.kind() >= Kind::NumberLiteral && v.kind() <= Kind::Number; }
bool is_string(const Type& v) noexcept { return v.kind() >= Kind::StringLiteral && v.kind() <= Kind::ExceptStrings; }
bool contains_number(const Type& v, double n) noexcept {
    const auto& r = v->range;
    switch (v.kind()) {
    case Kind::Number: return true;
    case Kind::NumberLiteral: return r.min == n || (std::isnan(r.min) && std::isnan(n));
    case Kind::IntInterval: return std::isfinite(n) && std::trunc(n) == n && r.min <= n && n <= r.max;
    case Kind::NonIntInterval: return std::isfinite(n) && std::trunc(n) != n && r.min < n && n < r.max;
    case Kind::Interval: return (r.open_min ? r.min < n : r.min <= n) && (r.open_max ? n < r.max : n <= r.max);
    default: return false;
    }
}
std::string type_id(const Type& v) {
    const auto& r = v->range;
    switch (v.kind()) {
    case Kind::Never: return "never";
    case Kind::Any: return "any";
    case Kind::Number: return "number";
    case Kind::NumberLiteral: return format(r.min);
    case Kind::Interval: return format(r.min) + (r.open_min ? "!.." : "..") + (r.open_max ? "!" : "") + format(r.max);
    case Kind::IntInterval: return "int(" + format(r.min) + ".." + format(r.max) + ")";
    case Kind::NonIntInterval: return "nonInt(" + format(r.min) + ".." + format(r.max) + ")";
    case Kind::String: return "string";
    case Kind::StringLiteral: return JsonValue(v->text).stringify_js();
    case Kind::Struct: return "anyStruct";
    case Kind::Instance: {
        auto text = v->descriptor->name;
        if (v->items.empty()) return text;
        text += " { ";
        for (size_t i = 0; i < v->items.size(); ++i) {
            if (i) text += ", ";
            text += v->descriptor->fields[i].name + ": " + type_id(v->items[i]);
        }
        return text + " }";
    }
    case Kind::Union: {
        std::string text;
        for (const auto& member : v->items) {
            if (!text.empty()) text += " | ";
            text += type_id(member);
        }
        return text;
    }
    case Kind::ExceptStrings: {
        std::string text;
        for (const auto& value : canonical_exclusions(v->strings, compare_text)) {
            if (!text.empty()) text += " | ";
            text += JsonValue(value).stringify_js();
        }
        return "invStrSet(" + text + ")";
    }
    case Kind::ExceptStructs: {
        std::string text;
        for (const auto& member : canonical_exclusions(v->items, compare_struct_descriptors)) {
            if (!text.empty()) text += " | ";
            text += member->descriptor->name;
        }
        return "notStructs(" + text + ")";
    }
    }
    throw std::logic_error("Unknown type");
}
bool equal(const Type& a, const Type& b) {
    if (a.operator->() == b.operator->()) return true;
    if (a.kind() != b.kind()) return false;
    if (a.kind() == Kind::NumberLiteral) return contains_number(a, b->range.min);
    return type_id(a) == type_id(b);
}
Type unite(std::vector<Type> values) {
    std::vector<Type> set;
    // Start with the last already-canonical union, as the order of approximate numeric merges matters.
    for (auto it = values.rbegin(); it != values.rend(); ++it) {
        if (it->kind() == Kind::Any) return any();
        if (it->kind() == Kind::Union) {
            set = (*it)->items;
            values.erase(std::next(it).base());
            break;
        }
    }
    for (auto& value : values) {
        if (value.kind() == Kind::Any) return any();
        if (value.kind() == Kind::Never) continue;
        if (value.kind() == Kind::Union) {
            for (auto& item : value->items) insert_member(set, item);
        } else insert_member(set, value);
    }
    if (set.empty()) return {};
    if (set.size() == 1) return set.front();
    std::ranges::stable_sort(set, [](const Type& a, const Type& b) { return compare_types(a, b) < 0; });
    if (set.size() == 3 && set[0].kind() == Kind::Number && set[1].kind() == Kind::String && set[2].kind() == Kind::Struct) return any();
    TypeData d;
    d.kind = Kind::Union;
    d.items = std::move(set);
    return Type(std::move(d));
}
Type unite(const Type& a, const Type& b) { return unite(std::vector<Type>{a,b}); }
Type intersect(const Type& a, const Type& b) {
    if (a.kind() == Kind::Never || b.kind() == Kind::Never) return {};
    if (a.kind() == Kind::Any || a.operator->() == b.operator->()) return b;
    if (b.kind() == Kind::Any) return a;
    if (a.kind() == Kind::Union || b.kind() == Kind::Union) {
        std::vector<Type> parts;
        const auto append = [&](const Type& left, const Type& right) {
            auto result = intersect(left, right);
            if (result.kind() == Kind::Union) parts.insert(parts.end(), result->items.begin(), result->items.end());
            else if (result.kind() != Kind::Never) parts.push_back(std::move(result));
        };
        const auto right = [&](const Type& left) {
            if (b.kind() == Kind::Union) for (const Type& member : b->items) append(left, member);
            else append(left, b);
        };
        if (a.kind() == Kind::Union) for (const Type& member : a->items) right(member);
        else right(a);
        return unite(std::move(parts));
    }
    if (is_numeric(a) || is_numeric(b)) return is_numeric(a) && is_numeric(b) ? intersect_numbers(a, b) : Type{};
    if (is_string(a) || is_string(b)) {
        if (!is_string(a) || !is_string(b)) return {};
        if (a.kind() == Kind::String) return b;
        if (b.kind() == Kind::String) return a;
        if (a.kind() == Kind::StringLiteral) {
            if (b.kind() == Kind::StringLiteral) return a->text == b->text ? a : Type{};
            return excludes(b, a->text) ? Type{} : a;
        }
        if (b.kind() == Kind::StringLiteral) return intersect(b, a);
        auto excluded = a->strings;
        excluded.insert(excluded.end(), b->strings.begin(), b->strings.end());
        auto result = except_strings(std::move(excluded));
        if (result->strings.size() == a->strings.size()) return a;
        if (result->strings.size() == b->strings.size()) return b;
        return result;
    }
    if (a.kind() == Kind::Struct) return b;
    if (b.kind() == Kind::Struct) return a;
    if (a.kind() == Kind::ExceptStructs) {
        if (b.kind() == Kind::Instance) return excludes(a,b) ? Type{} : b;
        auto excluded = a->items;
        excluded.insert(excluded.end(), b->items.begin(), b->items.end());
        auto result = except_structs(std::move(excluded));
        if (result->items.size() == a->items.size()) return a;
        if (result->items.size() == b->items.size()) return b;
        return result;
    }
    if (b.kind() == Kind::ExceptStructs) return intersect(b, a);
    if (a->descriptor != b->descriptor) return {};
    std::vector<Type> fields;
    for (size_t i = 0; i < a->items.size(); ++i) {
        auto v = intersect(a->items[i], b->items[i]);
        if (v.kind() == Kind::Never) return {};
        fields.push_back(std::move(v));
    }
    return instance(a->descriptor, std::move(fields));
}
bool is_subset(const Type& a, const Type& b) {
    if (a.kind() == Kind::Never || b.kind() == Kind::Any) return true;
    if (a.kind() == Kind::Any || b.kind() == Kind::Never) return false;
    return equal(intersect(a, b), a);
}
Type without(const Type& a, const Type& b) {
    if (b.kind() == Kind::Any || a.kind() == Kind::Never) return {};
    if (b.kind() == Kind::Never) return a;
    if (a.kind() == Kind::Any) return unite({without(number(), b), without(string(), b), without(any_struct(), b)});
    if (b.kind() == Kind::Union) {
        Type r = a;
        for (auto& member : b->items) r = without(r, member);
        return r;
    }
    if (a.kind() == Kind::Union) {
        std::vector<Type> items;
        for (auto& member : a->items) items.push_back(without(member, b));
        return unite(std::move(items));
    }
    if (is_numeric(a) || is_numeric(b)) return is_numeric(a) && is_numeric(b) ? subtract_numbers(a,b) : a;
    if (is_string(a) || is_string(b)) {
        if (!is_string(a) || !is_string(b)) return a;
        if (b.kind() == Kind::String) return {};
        if (a.kind() == Kind::StringLiteral) return intersect(a,b).kind() == Kind::Never ? a : Type{};
        if (b.kind() == Kind::StringLiteral) {
            auto excluded = a->strings;
            excluded.push_back(b->text);
            return except_strings(std::move(excluded));
        }
        std::vector<Type> values;
        for (const auto& s : b->strings) if (!excludes(a, s)) values.push_back(literal(s));
        return unite(std::move(values));
    }
    if (b.kind() == Kind::Struct) return {};
    if (a.kind() == Kind::Instance && b.kind() == Kind::Instance) return subtract_instances(a,b);
    Type complement;
    if (b.kind() == Kind::ExceptStructs) complement = unite(b->items);
    else {
        const Type full = instance(b->descriptor);
        complement = unite(subtract_instances(full, b), except_structs({full}));
    }
    return intersect(a, complement);
}

} // namespace cn::app::navi

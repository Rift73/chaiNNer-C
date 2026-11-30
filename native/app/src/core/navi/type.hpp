#pragma once

#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace cn::app::navi {

enum class Kind {
    Never, Any, NumberLiteral, IntInterval, NonIntInterval, Interval, Number,
    StringLiteral, String, ExceptStrings, Instance, ExceptStructs, Struct, Union
};

struct Range {
    double min = 0;
    double max = 0;
    bool open_min = false;
    bool open_max = false;
};
struct TypeData;
struct Descriptor;

// Values share immutable storage. A default-constructed value is the empty set.
class Type {
public:
    Type() = default;
    explicit Type(TypeData data);
    const TypeData* operator->() const noexcept;
    Kind kind() const noexcept;
private:
    std::shared_ptr<const TypeData> data_;
};

struct Field {
    std::string name;
    Type type;
};
struct Descriptor {
    std::string name;
    std::vector<Field> fields;
};
using DescriptorPtr = std::shared_ptr<const Descriptor>;

struct TypeData {
    Kind kind = Kind::Never;
    Range range;
    std::string text;
    DescriptorPtr descriptor;
    std::vector<Type> items;              // union members, instance fields or excluded default instances
    std::vector<std::string> strings;     // excluded string literals
};

Type any();
Type number();
Type string();
Type any_struct();
Type literal(double value);
Type literal(std::string value);
Type interval(double min, double max, bool open_min = false, bool open_max = false);
Type int_interval(double min, double max);
Type non_int_interval(double min, double max);
Type instance(DescriptorPtr descriptor);
Type instance(DescriptorPtr descriptor, std::vector<Type> fields);
Type except_strings(std::vector<std::string> strings);
Type except_structs(std::vector<Type> defaults);
std::optional<Type> field(const Type& value, std::string_view name);
bool is_numeric(const Type& value) noexcept;
bool is_string(const Type& value) noexcept;
bool contains_number(const Type& value, double n) noexcept;
std::string type_id(const Type& value);
bool equal(const Type& a, const Type& b);
Type unite(std::vector<Type> values);
Type unite(const Type& a, const Type& b);
Type intersect(const Type& a, const Type& b);
Type without(const Type& left, const Type& right);
bool is_subset(const Type& a, const Type& b);

// Primitive numeric cases of the set operations. A missing merge keeps both union members.
Type intersect_numbers(const Type& a, const Type& b);
std::optional<std::vector<Type>> merge_numbers(const Type& a, const Type& b);
Type subtract_numbers(const Type& a, const Type& b);

} // namespace cn::app::navi

#pragma once

#include "type.hpp"

#include <algorithm>
#include <span>

namespace cn::app::navi {

class Scope;
std::optional<Type> call_builtin(std::string_view name, std::span<const Type> arguments, const Scope& scope);
std::optional<Type> call_number_builtin(std::string_view name, std::span<const Type> arguments, const Scope& scope);

// Apply a primitive intrinsic to every combination of union members, in argument order.
template<class F>
Type distribute(std::span<const Type> arguments, const F& primitive) {
    const auto first = std::find_if(arguments.begin(), arguments.end(), [](const Type& value) {
        return value.kind() == Kind::Union || value.kind() == Kind::Never;
    });
    if (first == arguments.end()) return primitive(arguments);
    if (first->kind() == Kind::Never) return {};
    std::vector<Type> values(arguments.begin(), arguments.end());
    std::vector<Type> result;
    const auto visit = [&](const auto& self, size_t i) -> void {
        if (i == arguments.size()) {
            result.push_back(primitive(std::span<const Type>(values)));
        } else if (arguments[i].kind() == Kind::Union) {
            for (const auto& item : arguments[i]->items) {
                values[i] = item;
                self(self, i + 1);
            }
        } else if (arguments[i].kind() != Kind::Never) {
            self(self, i + 1);
        }
    };
    visit(visit, static_cast<size_t>(first - arguments.begin()));
    return unite(std::move(result));
}

} // namespace cn::app::navi

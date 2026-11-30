#pragma once

#include "parser.hpp"

#include <functional>
#include <map>
#include <mutex>
#include <span>

namespace cn::app::navi {

class Scope;
using ScopePtr = std::shared_ptr<const Scope>;
using Intrinsic = std::function<Type(const Scope&, std::span<const Type>)>;

struct EvaluationError : std::runtime_error {
    EvaluationError(std::string category, std::string message,
                    std::vector<std::string> similar_names = {});

    std::string category;
    std::vector<std::string> similar_names;
};

class Scope : public std::enable_shared_from_this<Scope> {
public:
    bool contains(std::string_view name) const;

private:
    friend class ScopeBuilder;
    friend class Evaluator;

    struct Signature {
        std::vector<Type> parameters;
        std::optional<Type> varargs;
    };

    using EntryValue = std::variant<Type, StructDefinition, VariableDefinition,
                                    FunctionDefinition, IntrinsicDeclaration>;

    struct Cache {
        std::optional<DescriptorPtr> descriptor;
        std::optional<Type> result;
        std::optional<Signature> signature;
    };

    struct Entry {
        explicit Entry(EntryValue value, Intrinsic intrinsic = {});
        std::string_view kind() const;

        EntryValue value;
        Intrinsic intrinsic;
        mutable Cache cache;
    };

    using Entries = std::map<std::string, Entry, std::less<>>;

    Scope(ScopePtr parent, Entries entries, std::vector<std::string> names);

    ScopePtr parent_;
    Entries entries_;
    std::vector<std::string> names_;
    mutable std::mutex cache_mutex_;
};

class ScopeBuilder {
public:
    explicit ScopeBuilder(std::string name, ScopePtr parent = {});

    void add(Definition definition, DescriptorPtr descriptor = {});
    void bind(std::string name, Type value);
    void add_intrinsic(Definition declaration, Intrinsic implementation);
    ScopePtr finish() const &;
    ScopePtr finish() &&;

private:
    void add_entry(std::string name, Scope::Entry entry);

    std::string name_;
    ScopePtr parent_;
    Scope::Entries entries_;
    std::vector<std::string> names_;
};

ScopePtr global_scope();
Type builtin_boolean(bool value);

Type evaluate(const Expr& expression, const Scope& scope);
Type evaluate(std::string_view source, const Scope& scope);
Type resolve_type(std::string_view name, const Scope& scope);

} // namespace cn::app::navi

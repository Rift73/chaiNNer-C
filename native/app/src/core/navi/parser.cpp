#include "parser.hpp"

#include "core/json.hpp"

#include <cmath>
#include <iterator>
#include <limits>
#include <unordered_set>
#include <utility>

namespace cn::app::navi {

ParseError::ParseError(std::size_t position, std::string message)
    : std::runtime_error(std::move(message)), offset(position) {}

namespace {

enum class TokenKind {
    End, Identifier, Number, String, Interval, IntInterval, NonIntInterval,
    Semicolon, Assign, Brace, CloseBrace, Paren, CloseParen, Comma, Arrow, Dot, Colon, Namespace,
    BitAnd, BitOr, Spread, Plus, Minus, Star, Slash, Power, Eq, Ne, Gt, Lt, Ge, Le,
    And, As, Def, Else, Enum, If, Intrinsic, Let, Match, Not, Or, Struct, Reserved, Discard
};

struct Token {
    TokenKind kind;
    std::size_t offset;
    std::size_t end;
    std::size_t close = 0;
    bool has_arm = false;
};

struct Spelling {
    std::string_view text;
    TokenKind kind;
};

using K = TokenKind;

constexpr Spelling keywords[] = {
    {"and", K::And}, {"as", K::As}, {"def", K::Def}, {"else", K::Else},
    {"enum", K::Enum}, {"if", K::If}, {"intrinsic", K::Intrinsic}, {"let", K::Let},
    {"match", K::Match}, {"not", K::Not}, {"or", K::Or}, {"struct", K::Struct},
    {"self", K::Reserved}, {"trait", K::Reserved},
};

constexpr Spelling punctuation[] = {
    {"=>", K::Arrow}, {"::", K::Namespace}, {"**", K::Power},
    {"==", K::Eq}, {"!=", K::Ne}, {">=", K::Ge}, {"<=", K::Le},
    {";", K::Semicolon}, {"=", K::Assign}, {"{", K::Brace}, {"}", K::CloseBrace},
    {"(", K::Paren}, {")", K::CloseParen}, {",", K::Comma}, {".", K::Dot},
    {":", K::Colon}, {"&", K::BitAnd}, {"|", K::BitOr}, {"+", K::Plus},
    {"-", K::Minus}, {"*", K::Star}, {"/", K::Slash}, {">", K::Gt}, {"<", K::Lt},
    {"_", K::Discard},
};

char at(std::string_view source, std::size_t position) {
    return position < source.size() ? source[position] : '\0';
}

bool digit(char c) { return c >= '0' && c <= '9'; }
bool letter(char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'); }
bool name_character(char c) { return letter(c) || digit(c) || c == '_'; }
bool space(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; }

std::size_t skip_space(std::string_view text, std::size_t pos) {
    while (space(at(text, pos))) ++pos;
    return pos;
}

std::size_t decimal_integer_end(std::string_view text, std::size_t pos) {
    if (at(text, pos) == '0') return pos + 1;
    while (digit(at(text, pos))) ++pos;
    return pos;
}

std::size_t number_end(std::string_view text, std::size_t start) {
    const auto pos = start + (at(text, start) == '-');
    if (text.substr(pos).starts_with("inf")) return pos + 3;
    if (pos == start && text.substr(pos).starts_with("nan")) return pos + 3;

    auto end = decimal_integer_end(text, pos);
    if (end == pos) return start;
    if (at(text, end) == '.' && digit(at(text, end + 1))) {
        ++end;
        while (digit(at(text, end))) ++end;
    }
    if (at(text, end) == 'e' || at(text, end) == 'E') {
        auto exponent = end + 1;
        if (at(text, exponent) == '+' || at(text, exponent) == '-') ++exponent;
        const auto candidate = decimal_integer_end(text, exponent);
        if (candidate > exponent) end = candidate;
    }
    return end;
}

std::size_t interval_end(std::string_view text, std::size_t start, bool allow_open) {
    auto pos = number_end(text, start);
    if (allow_open && at(text, pos) == '!') ++pos;
    if (!text.substr(pos).starts_with("..")) return start;
    pos += 2;
    if (allow_open && at(text, pos) == '!') ++pos;
    return number_end(text, pos);
}

std::size_t wrapped_interval_end(std::string_view text, std::size_t pos) {
    pos = skip_space(text, pos);
    if (at(text, pos) != '(') return 0;
    pos = skip_space(text, pos + 1);
    const auto end = interval_end(text, pos, false);
    if (end == pos) return 0;
    const auto close = skip_space(text, end);
    return at(text, close) == ')' ? close + 1 : 0;
}

Token lex_token(std::string_view text, std::size_t start) {
    const auto rest = text.substr(start);
    if (rest.starts_with("...")) return {K::Spread, start, start + 3};
    if (rest.starts_with("int")) {
        const auto end = wrapped_interval_end(text, start + 3);
        if (end != 0) return {K::IntInterval, start, end};
    }
    if (rest.starts_with("nonInt")) {
        const auto end = wrapped_interval_end(text, start + 6);
        if (end != 0) return {K::NonIntInterval, start, end};
    }
    const auto end = interval_end(text, start, true);
    if (end != start) return {K::Interval, start, end};

    const auto numeric = number_end(text, start);
    if (letter(rest.front())) {
        auto name_end = start + 1;
        while (name_character(at(text, name_end))) ++name_end;
        if (numeric >= name_end) return {K::Number, start, numeric};
        const auto word = text.substr(start, name_end - start);
        for (const auto& keyword : keywords) {
            if (word == keyword.text) return {keyword.kind, start, name_end};
        }
        return {K::Identifier, start, name_end};
    }
    if (numeric != start) return {K::Number, start, numeric};

    if (rest.front() == '"') {
        for (auto pos = start + 1; pos < text.size(); ++pos) {
            const auto c = static_cast<unsigned char>(text[pos]);
            if (c == '"') return {K::String, start, pos + 1};
            if (c < 0x20) throw ParseError(pos, "Control character in string literal");
            if (c == '\\' && pos + 1 < text.size()) ++pos;
        }
        throw ParseError(start, "Unterminated string literal");
    }
    for (const auto& symbol : punctuation) {
        if (rest.starts_with(symbol.text)) return {symbol.kind, start, start + symbol.text.size()};
    }
    throw ParseError(start, "Unexpected character in Navi expression");
}

std::vector<Token> lex(std::string_view text) {
    std::vector<Token> tokens;
    std::vector<std::size_t> open_groups;
    for (std::size_t pos = 0; (pos = skip_space(text, pos)) < text.size();) {
        const auto rest = text.substr(pos);
        if (rest.starts_with("//")) {
            pos = text.find_first_of("\r\n", pos + 2);
            if (pos == std::string_view::npos) break;
            continue;
        }
        if (rest.starts_with("/*")) {
            const auto end = text.find("*/", pos + 2);
            if (end == std::string_view::npos) throw ParseError(pos, "Unterminated block comment");
            pos = end + 2;
            continue;
        }

        const auto token = lex_token(text, pos);
        if (token.kind == K::Brace || token.kind == K::Paren) {
            open_groups.push_back(tokens.size());
        } else if (token.kind == K::CloseBrace || token.kind == K::CloseParen) {
            const auto opener = token.kind == K::CloseBrace ? K::Brace : K::Paren;
            if (open_groups.empty() || tokens[open_groups.back()].kind != opener)
                throw ParseError(pos, "Unmatched closing delimiter");
            tokens[open_groups.back()].close = tokens.size();
            open_groups.pop_back();
        } else if (token.kind == K::Arrow && !open_groups.empty()) {
            tokens[open_groups.back()].has_arm = true;
        }
        tokens.push_back(token);
        pos = token.end;
    }
    if (!open_groups.empty())
        throw ParseError(text.size(), "Unclosed delimiter in Navi expression");
    tokens.push_back({K::End, text.size(), text.size()});
    return tokens;
}

template<class Node>
Expr make_expression(Node node) {
    return std::make_shared<const Expression>(Expression{std::move(node)});
}

Expr named(std::string name) {
    return make_expression(NamedExpression{std::move(name)});
}

Expr call(std::string_view name, std::vector<Expr> args) {
    return make_expression(CallExpression{std::string(name), std::move(args)});
}

Expr scope(std::vector<Definition> definitions, Expr result) {
    if (definitions.empty()) return result;
    return make_expression(ScopeExpression{std::move(definitions), std::move(result)});
}

double number_literal(std::string_view text, std::size_t offset) {
    if (text == "nan") return std::numeric_limits<double>::quiet_NaN();
    if (text == "inf") return std::numeric_limits<double>::infinity();
    if (text == "-inf") return -std::numeric_limits<double>::infinity();
    const auto parsed = parse_json(text);
    if (!parsed.ok || !parsed.value.is_number())
        throw ParseError(offset + parsed.offset, "Invalid numeric literal");
    return parsed.value.as_number();
}

bool integral_bound(double value) {
    return value == std::trunc(value);
}

Expr interval_literal(TokenKind kind, double min, double max, bool open_min, bool open_max,
                      std::size_t offset) {
    if (!(min < max)) throw ParseError(offset, "Interval minimum must be smaller than its maximum");
    if (kind == K::Interval) return make_expression(interval(min, max, open_min, open_max));
    if (!integral_bound(min) || !integral_bound(max))
        throw ParseError(offset, "Integer range bounds must be integers or infinity");
    return make_expression(kind == K::IntInterval ? int_interval(min, max) : non_int_interval(min, max));
}

Expr interval_expression(const Token& token, std::string_view text) {
    if (token.kind != K::Interval) {
        text.remove_prefix(text.find('(') + 1);
        text.remove_suffix(1);
        text.remove_prefix(skip_space(text, 0));
        while (!text.empty() && space(text.back())) text.remove_suffix(1);
    }
    const auto divider = text.find("..");
    auto minimum = text.substr(0, divider);
    auto maximum = text.substr(divider + 2);
    const bool open_min = minimum.ends_with('!');
    const bool open_max = maximum.starts_with('!');
    if (open_min) minimum.remove_suffix(1);
    if (open_max) maximum.remove_prefix(1);
    const auto min = number_literal(minimum.empty() ? "-inf" : minimum, token.offset);
    const auto max = number_literal(maximum.empty() ? "inf" : maximum, token.offset);
    return interval_literal(token.kind, min, max, open_min, open_max, token.offset);
}

bool starts_definition(TokenKind kind) {
    return kind == K::Def || kind == K::Enum || kind == K::Let || kind == K::Struct;
}

bool starts_expression(TokenKind kind) {
    switch (kind) {
    case K::Identifier: case K::Number: case K::String: case K::Interval:
    case K::IntInterval: case K::NonIntInterval: case K::Paren: case K::Brace:
    case K::If: case K::Match: case K::Not: case K::Minus:
        return true;
    default:
        return false;
    }
}

class Parser {
public:
    explicit Parser(std::string_view source)
        : source_(source), tokens_(lex(source)), limit_(tokens_.size() - 1) {}

    Expr expression_document() {
        std::vector<Definition> definitions;
        read_definitions(definitions, true);
        auto result = expression();
        expect(K::End, "end of expression");
        return scope(std::move(definitions), std::move(result));
    }

    std::vector<Definition> definition_document() {
        std::vector<Definition> definitions;
        std::vector<Definition> declarations;
        while (kind() != K::End) {
            if (consume(K::Intrinsic)) {
                declarations.emplace_back(intrinsic());
            } else {
                read_definition(definitions, false);
            }
        }
        definitions.insert(definitions.end(), std::make_move_iterator(declarations.begin()),
                           std::make_move_iterator(declarations.end()));
        return definitions;
    }

private:
    enum class Body { If, Match, Function, FunctionWithResult };

    std::string_view source_;
    std::vector<Token> tokens_;
    std::size_t pos_ = 0;
    std::size_t limit_;

    TokenKind kind(std::size_t lookahead = 0) const {
        const auto index = pos_ + lookahead;
        return at_index(index);
    }

    TokenKind at_index(std::size_t index) const {
        return index < limit_ ? tokens_[index].kind : K::End;
    }

    std::string_view spelling(const Token& token) const {
        return source_.substr(token.offset, token.end - token.offset);
    }

    [[noreturn]] void fail(std::string message) const {
        throw ParseError(tokens_[pos_].offset, std::move(message));
    }

    bool consume(TokenKind expected) {
        if (kind() != expected) return false;
        if (expected != K::End) ++pos_;
        return true;
    }

    void expect(TokenKind expected, std::string_view description) {
        if (!consume(expected)) fail("Expected " + std::string(description));
    }

    std::string identifier() {
        if (kind() != K::Identifier) fail("Expected identifier");
        return std::string(spelling(tokens_[pos_++]));
    }

    std::string name() {
        auto result = identifier();
        while (consume(K::Namespace)) {
            result += "::";
            if (kind() == K::And || kind() == K::Or || kind() == K::Not)
                result += spelling(tokens_[pos_++]);
            else
                result += identifier();
        }
        return result;
    }

    template<class ParseItem>
    auto comma_list(TokenKind close, std::string_view close_description, ParseItem parse_item) {
        std::vector<decltype(parse_item())> items;
        while (kind() != close) {
            items.push_back(parse_item());
            if (!consume(K::Comma)) break;
        }
        expect(close, close_description);
        return items;
    }

    TypedBinding typed_binding() {
        auto id = identifier();
        expect(K::Colon, "':'");
        return {std::move(id), expression()};
    }

    std::vector<TypedBinding> struct_definition_fields() {
        expect(K::Brace, "'{'");
        std::unordered_set<std::string> names;
        return comma_list(K::CloseBrace, "'}'", [&] {
            const auto offset = tokens_[pos_].offset;
            auto field = typed_binding();
            if (!names.insert(field.name).second)
                throw ParseError(offset, "Duplicate struct field " + field.name);
            return field;
        });
    }

    IntrinsicDeclaration intrinsic() {
        expect(K::Def, "'def' after 'intrinsic'");
        auto id = name();
        expect(K::Paren, "'('");
        std::vector<TypedBinding> parameters;
        std::optional<TypedBinding> varargs;
        while (kind() != K::CloseParen) {
            if (consume(K::Spread)) {
                varargs = typed_binding();
                consume(K::Comma);
                break;
            }
            parameters.push_back(typed_binding());
            if (!consume(K::Comma)) break;
        }
        expect(K::CloseParen, "')'");
        auto constraint = consume(K::Colon) ? expression() : Expr{};
        expect(K::Semicolon, "';'");
        return {std::move(id), std::move(parameters), std::move(varargs), std::move(constraint)};
    }

    void read_definitions(std::vector<Definition>& definitions, bool with_result) {
        while (starts_definition(kind())) read_definition(definitions, with_result);
    }

    void read_definition(std::vector<Definition>& definitions, bool with_result) {
        if (consume(K::Struct)) {
            auto id = name();
            auto fields = consume(K::Semicolon) ? std::vector<TypedBinding>{} : struct_definition_fields();
            definitions.emplace_back(StructDefinition{std::move(id), std::move(fields)});
        } else if (consume(K::Let)) {
            auto id = name();
            auto constraint = consume(K::Colon) ? expression() : Expr{};
            expect(K::Assign, "'='");
            auto value = expression();
            expect(K::Semicolon, "';'");
            definitions.emplace_back(VariableDefinition{std::move(id), std::move(value), std::move(constraint)});
        } else if (consume(K::Def)) {
            definitions.emplace_back(function_definition(with_result));
        } else if (consume(K::Enum)) {
            enum_definition(definitions);
        } else {
            fail("Expected definition");
        }
    }

    FunctionDefinition function_definition(bool with_result) {
        auto id = name();
        expect(K::Paren, "'('");
        auto parameters = comma_list(K::CloseParen, "')'", [&] { return typed_binding(); });
        auto constraint = consume(K::Colon)
            ? expression_before_body(with_result ? Body::FunctionWithResult : Body::Function)
            : Expr{};
        Expr body;
        if (consume(K::Assign)) {
            body = expression();
            expect(K::Semicolon, "';'");
        } else {
            body = scope_expression();
        }
        return {std::move(id), std::move(parameters), std::move(body), std::move(constraint)};
    }

    void enum_definition(std::vector<Definition>& definitions) {
        const auto id = name();
        expect(K::Brace, "'{'");
        std::vector<Expr> alternatives;
        std::vector<Definition> variants;
        // The enum grammar also accepts adjacent variant names without a comma.
        while (kind() == K::Identifier) {
            auto qualified = id + "::" + identifier();
            alternatives.push_back(named(qualified));
            auto fields = kind() == K::Brace ? struct_definition_fields() : std::vector<TypedBinding>{};
            variants.emplace_back(StructDefinition{std::move(qualified), std::move(fields)});
            consume(K::Comma);
        }
        expect(K::CloseBrace, "'}'");
        definitions.emplace_back(VariableDefinition{id, make_expression(UnionExpression{std::move(alternatives)}), {}});
        definitions.insert(definitions.end(), std::make_move_iterator(variants.begin()),
                           std::make_move_iterator(variants.end()));
    }

    Expr scope_expression() {
        expect(K::Brace, "'{'");
        std::vector<Definition> definitions;
        read_definitions(definitions, true);
        auto result = expression();
        expect(K::CloseBrace, "'}'");
        return scope(std::move(definitions), std::move(result));
    }

    bool possible_body(std::size_t opener, Body body) const {
        const auto& group = tokens_[opener];
        const auto after = at_index(group.close + 1);
        const auto first = tokens_[opener + 1].kind;
        if (body == Body::If) return after == K::Else;
        if (body == Body::Match)
            return (group.has_arm || first == K::CloseBrace) && after != K::Brace;

        // A field list with an explicit type, trailing comma or spread cannot be a scope.
        const auto second = at_index(opener + 2);
        if (first == K::Identifier && (second == K::Colon || second == K::Comma)) return false;
        if (!starts_definition(first) && !starts_expression(first)) return false;
        if (body == Body::FunctionWithResult)
            return starts_definition(after) || starts_expression(after);
        return starts_definition(after) || after == K::Intrinsic || after == K::End;
    }

    // A name followed by a brace can start a struct literal or end the
    // expression immediately before a body. Match balanced groups first,
    // then parse the prefix without letting it consume a candidate delimiter.
    Expr expression_before_body(Body body) {
        const auto start = pos_;
        const auto outer_limit = limit_;
        std::optional<ParseError> error;
        for (auto i = start; i < outer_limit;) {
            const auto& token = tokens_[i];
            const auto k = token.kind;
            const bool assignment = k == K::Assign && (body == Body::Function || body == Body::FunctionWithResult);
            if (assignment || (k == K::Brace && possible_body(i, body))) {
                limit_ = i;
                try {
                    auto result = expression();
                    expect(K::End, "end of expression before body");
                    limit_ = outer_limit;
                    return result;
                } catch (const ParseError& failure) {
                    limit_ = outer_limit;
                    pos_ = start;
                    if (!error || error->offset < failure.offset) error = failure;
                }
            }
            if (k == K::Assign || k == K::Semicolon || k == K::Comma || k == K::Arrow
                || k == K::CloseBrace || k == K::CloseParen || k == K::As) break;
            i = (k == K::Brace || k == K::Paren) ? token.close + 1 : i + 1;
        }
        if (error) throw *error;
        fail("Expected an expression and its body");
    }

    Expr struct_expression(std::string id) {
        expect(K::Brace, "'{'");
        StructExpression value{std::move(id), {}, {}};
        bool reading_fields = false;
        while (kind() != K::CloseBrace) {
            if (!reading_fields && consume(K::Spread)) {
                value.spreads.push_back(expression());
            } else {
                reading_fields = true;
                auto field = identifier();
                auto type = consume(K::Colon) ? expression() : named(field);
                value.fields.push_back({std::move(field), std::move(type)});
            }
            if (!consume(K::Comma)) break;
        }
        expect(K::CloseBrace, "'}'");
        return make_expression(std::move(value));
    }

    MatchArm match_arm() {
        auto pattern = consume(K::Discard) ? make_expression(any()) : expression();
        std::optional<std::string> binding;
        if (consume(K::As)) binding = identifier();
        expect(K::Arrow, "'=>'");
        return {std::move(pattern), std::move(binding), expression()};
    }

    Expr match_expression() {
        auto of = expression_before_body(Body::Match);
        expect(K::Brace, "'{'");
        auto arms = comma_list(K::CloseBrace, "'}'", [&] { return match_arm(); });
        if (const auto* id = std::get_if<NamedExpression>(&of->value)) {
            for (auto& arm : arms) {
                if (arm.binding && *arm.binding == id->name) continue;
                if (!arm.binding && id->name.find("::") == std::string::npos) {
                    arm.binding = id->name;
                    continue;
                }
                // The scrutinee and an explicit alias both see the narrowed value.
                const auto temp = named("__temp");
                std::vector<Definition> aliases{VariableDefinition{id->name, temp, {}}};
                if (arm.binding) aliases.emplace_back(VariableDefinition{*arm.binding, temp, {}});
                arm.binding = "__temp";
                arm.to = scope(std::move(aliases), std::move(arm.to));
            }
        }
        return make_expression(MatchExpression{std::move(of), std::move(arms)});
    }

    Expr if_expression() {
        auto condition = expression_before_body(Body::If);
        auto when_true = scope_expression();
        expect(K::Else, "'else'");
        auto when_false = consume(K::If) ? if_expression() : scope_expression();
        return make_expression(MatchExpression{std::move(condition), {
            {make_expression(BuiltinBoolean{true}), std::nullopt, std::move(when_true)},
            {make_expression(BuiltinBoolean{false}), std::nullopt, std::move(when_false)},
        }});
    }

    Expr primary() {
        const auto token = tokens_[pos_];
        switch (kind()) {
        case K::Number:
            ++pos_;
            return make_expression(literal(number_literal(spelling(token), token.offset)));
        case K::String: {
            ++pos_;
            auto parsed = parse_json(spelling(token));
            if (!parsed.ok || !parsed.value.is_string())
                throw ParseError(token.offset + parsed.offset, "Invalid string literal");
            return make_expression(literal(parsed.value.as_string()));
        }
        case K::Interval: case K::IntInterval: case K::NonIntInterval:
            ++pos_;
            return interval_expression(token, spelling(token));
        case K::Paren: {
            ++pos_;
            auto result = expression();
            expect(K::CloseParen, "')'");
            return result;
        }
        case K::Brace:
            return scope_expression();
        case K::If:
            ++pos_;
            return if_expression();
        case K::Match:
            ++pos_;
            return match_expression();
        case K::Identifier:
            break;
        default:
            fail("Expected Navi expression");
        }

        auto id = name();
        if (consume(K::Paren))
            return call(id, comma_list(K::CloseParen, "')'", [&] { return expression(); }));
        if (kind() == K::Brace) return struct_expression(std::move(id));
        if (id == "any") return make_expression(any());
        if (id == "never") return make_expression(Type{});
        if (id == "number") return make_expression(number());
        if (id == "string") return make_expression(string());
        return named(std::move(id));
    }

    Expr field_access() {
        auto result = primary();
        while (consume(K::Dot)) result = make_expression(FieldAccessExpression{std::move(result), identifier()});
        return result;
    }

    Expr exponent() {
        const auto offset = tokens_[pos_].offset;
        const auto negate = consume(K::Minus);
        auto first = field_access();
        if (consume(K::Power)) {
            if (negate) throw ParseError(offset, "Negation of exponentiation requires parentheses");
            return call("number::pow", {std::move(first), field_access()});
        }
        return negate ? call("number::neg", {std::move(first)}) : first;
    }

    Expr multiplication() {
        auto first = exponent();
        if (kind() != K::Star && kind() != K::Slash) return first;
        std::vector<Expr> result{std::move(first)};
        while (kind() == K::Star || kind() == K::Slash) {
            const auto divide = tokens_[pos_++].kind == K::Slash;
            auto next = exponent();
            result.push_back(divide ? call("number::rec", {std::move(next)}) : std::move(next));
        }
        return call("number::mul", std::move(result));
    }

    Expr addition() {
        auto first = multiplication();
        if (kind() != K::Plus && kind() != K::Minus) return first;
        std::vector<Expr> result{std::move(first)};
        while (kind() == K::Plus || kind() == K::Minus) {
            const auto subtract = tokens_[pos_++].kind == K::Minus;
            auto next = multiplication();
            result.push_back(subtract ? call("number::neg", {std::move(next)}) : std::move(next));
        }
        return call("number::add", std::move(result));
    }

    template<class Finish>
    Expr chain(TokenKind separator, Expr (Parser::*item)(), Finish finish) {
        auto first = (this->*item)();
        if (!consume(separator)) return first;
        std::vector<Expr> items{std::move(first)};
        do {
            items.push_back((this->*item)());
        } while (consume(separator));
        return finish(std::move(items));
    }

    Expr intersection() {
        return chain(K::BitAnd, &Parser::addition, [](auto items) {
            return make_expression(IntersectionExpression{std::move(items)});
        });
    }

    Expr union_expression() {
        return chain(K::BitOr, &Parser::intersection, [](auto items) {
            return make_expression(UnionExpression{std::move(items)});
        });
    }

    Expr comparison() {
        auto lhs = union_expression();
        std::string_view function;
        switch (kind()) {
        case K::Eq: function = "any::eq"; break;
        case K::Ne: function = "any::neq"; break;
        case K::Gt: function = "number::gt"; break;
        case K::Ge: function = "number::gte"; break;
        case K::Lt: function = "number::lt"; break;
        case K::Le: function = "number::lte"; break;
        default: return lhs;
        }
        ++pos_;
        return call(function, {std::move(lhs), union_expression()});
    }

    Expr logical_not() {
        std::size_t count = 0;
        while (consume(K::Not)) ++count;
        auto result = comparison();
        for (; count > 0; --count) result = call("bool::not", {std::move(result)});
        return result;
    }

    Expr logical_and() {
        return chain(K::And, &Parser::logical_not, [](auto items) { return call("bool::and", std::move(items)); });
    }

    Expr expression() {
        return chain(K::Or, &Parser::logical_and, [](auto items) { return call("bool::or", std::move(items)); });
    }
};

bool valid_identifier(std::string_view name) {
    if (name.empty() || !(letter(name.front()) || name.front() == '_')) return false;
    for (const auto c : name) {
        if (!name_character(c)) return false;
    }
    return true;
}

std::string json_name(const JsonValue& value, bool qualified = false) {
    if (!value.is_string()) throw ParseError(0, "Expected a Navi name string");
    const auto& name = value.as_string();
    std::string_view remaining = name;
    for (;;) {
        const auto separator = qualified ? remaining.find("::") : std::string_view::npos;
        if (!valid_identifier(remaining.substr(0, separator))) throw ParseError(0, "Invalid Navi name " + name);
        if (separator == std::string_view::npos) return name;
        remaining.remove_prefix(separator + 2);
    }
}

const JsonValue& property(const JsonValue& value, std::string_view name) {
    if (const auto* member = value.find(name)) return *member;
    throw ParseError(0, "Missing Navi expression property '" + std::string(name) + "'");
}

const JsonValue::Array& array(const JsonValue& value) {
    if (!value.is_array()) throw ParseError(0, "Expected a Navi expression array");
    return value.as_array();
}

std::vector<Expr> json_items(const JsonValue& value) {
    std::vector<Expr> items;
    const auto& children = array(value);
    items.reserve(children.size());
    for (const auto& item : children) items.push_back(parse_json_expression(item));
    return items;
}

double json_number(const JsonValue& value) {
    if (value.is_number()) return value.as_number();
    if (value.as_string() == "NaN") return std::numeric_limits<double>::quiet_NaN();
    if (value.as_string() == "inf") return std::numeric_limits<double>::infinity();
    if (value.as_string() == "-inf") return -std::numeric_limits<double>::infinity();
    throw ParseError(0, "Expected a Navi numeric literal");
}

} // namespace

Expr parse_expression(std::string_view source) {
    return Parser(source).expression_document();
}

std::vector<Definition> parse_definitions(std::string_view source) {
    return Parser(source).definition_document();
}

Expr parse_json_expression(const JsonValue& value) {
    if (value.is_bool()) return named(value.as_bool() ? "true" : "false");
    if (value.is_number()) return make_expression(literal(value.as_number()));
    if (value.is_string()) return parse_expression(value.as_string());
    if (value.is_array()) return make_expression(UnionExpression{json_items(value)});

    const auto& kind = property(value, "type").as_string();
    if (kind == "numeric-literal") return make_expression(literal(json_number(property(value, "value"))));
    if (kind == "string-literal") {
        const auto& text = property(value, "value");
        if (!text.is_string()) throw ParseError(0, "Expected a Navi string literal");
        return make_expression(literal(text.as_string()));
    }
    if (kind == "interval" || kind == "int-interval") {
        return interval_literal(kind == "interval" ? K::Interval : K::IntInterval,
                                json_number(property(value, "min")), json_number(property(value, "max")),
                                false, false, 0);
    }
    if (kind == "union") return make_expression(UnionExpression{json_items(property(value, "items"))});
    if (kind == "intersection") return make_expression(IntersectionExpression{json_items(property(value, "items"))});
    if (kind == "named") {
        auto id = json_name(property(value, "name"), true);
        const auto* fields = value.find("fields");
        if (!fields || fields->is_null()) return named(std::move(id));
        if (!fields->is_object()) throw ParseError(0, "Expected an object of named Navi fields");
        if (fields->as_object().empty()) return named(std::move(id));
        StructExpression result{std::move(id), {}, {}};
        for (const auto& [field, type] : fields->as_object()) {
            if (!valid_identifier(field)) throw ParseError(0, "Invalid Navi field name " + field);
            result.fields.push_back({field, parse_json_expression(type)});
        }
        return make_expression(std::move(result));
    }
    if (kind == "field-access") {
        return make_expression(FieldAccessExpression{parse_json_expression(property(value, "of")),
                                                      json_name(property(value, "field"))});
    }
    if (kind == "function-call")
        return call(json_name(property(value, "name"), true), json_items(property(value, "args")));
    if (kind == "match") {
        auto of = parse_json_expression(property(value, "of"));
        std::vector<MatchArm> arms;
        const auto& children = array(property(value, "arms"));
        arms.reserve(children.size());
        for (const auto& arm : children) {
            std::optional<std::string> binding;
            if (const auto* alias = arm.find("binding"); alias && !alias->is_null()) binding = json_name(*alias);
            arms.push_back({parse_json_expression(property(arm, "pattern")), std::move(binding),
                            parse_json_expression(property(arm, "to"))});
        }
        return make_expression(MatchExpression{std::move(of), std::move(arms)});
    }
    throw ParseError(0, "Unknown Navi expression kind '" + kind + "'");
}

} // namespace cn::app::navi

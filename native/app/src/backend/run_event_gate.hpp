#pragma once

#include <algorithm>
#include <cstddef>
#include <string>
#include <string_view>
#include <utility>

namespace cn::app {

// How many ended runs of this app session keep their run warnings (remember_ended_run).
inline constexpr std::size_t remembered_run_count = 4;

// Remembers the token of a whole chain's /run that ended or was stopped, the newest last, at most
// remembered_run_count of them. Preview runs are not remembered: an edit supersedes them.
template <class Tokens>
void remember_ended_run(Tokens& tokens, std::string token) {
    if (token.empty() || std::ranges::find(tokens, token) != tokens.end()) return;
    tokens.push_back(std::move(token));
    if (tokens.size() > remembered_run_count) tokens.erase(tokens.begin());
}

// Ends a /run's binding (`run`: its valid flag, whole_chain and token): a whole chain's token is remembered
// (remember_ended_run) before it is cleared, so the warning its cleanup sends after Stop, Save Video's notice of the
// video it kept, is still taken.
template <class Tokens, class Binding>
void end_run_binding(Tokens& tokens, Binding& run) {
    if (run.whole_chain) remember_ended_run(tokens, run.token);
    run.valid = false;
    run.token.clear();
}

// Whether an event of a /run reaches the app. One with a token belongs to the bound run with that token; one without,
// to the bound run while the backend has not shown that it tags such events (`tokens_echoed`). A run warning whose
// token is a remembered ended run's (`token_of_ended_run`) is taken too: a run's cleanup can send it after the run
// was reported stopped, and it only adds a notice.
inline bool takes_run_event(std::string_view event, bool run_bound, bool has_token, bool token_matches,
    bool token_of_ended_run, bool tokens_echoed) {
    if (has_token) return (run_bound && token_matches) || (event == "execution-warning" && token_of_ended_run);
    return run_bound && !tokens_echoed;
}

} // namespace cn::app

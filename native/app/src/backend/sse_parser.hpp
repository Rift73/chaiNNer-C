#pragma once

#include <functional>
#include <string>
#include <string_view>

namespace cn::app {

struct SseEvent {
    std::string event;
    std::string data;
};

// Incremental RFC/WHATWG Server-Sent Events parser.
class SseParser {
public:
    void feed(std::string_view chunk, const std::function<void(const SseEvent&)>& on_event);
    void reset();

private:
    void process_line(std::string_view line, const std::function<void(const SseEvent&)>& on_event);

    std::string line_buf_;
    std::string cur_event_;
    std::string cur_data_;
    bool has_data_ = false;
};

} // namespace cn::app

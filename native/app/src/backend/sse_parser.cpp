#include "backend/sse_parser.hpp"

#include <utility>

namespace cn::app {
namespace {

constexpr size_t kRetainedBufCap = 65536u;

void clear_and_shrink_if_large(std::string& s) {
    if (s.capacity() > kRetainedBufCap) {
        std::string().swap(s);
    } else {
        s.clear();
    }
}

} // namespace

void SseParser::reset() {
    clear_and_shrink_if_large(line_buf_);
    cur_event_.clear();
    clear_and_shrink_if_large(cur_data_);
    has_data_ = false;
}

void SseParser::feed(std::string_view chunk, const std::function<void(const SseEvent&)>& on_event) {
    size_t pos = 0;
    while (pos < chunk.size()) {
        const size_t nl = chunk.find('\n', pos);
        if (nl == std::string_view::npos) {
            line_buf_.append(chunk.data() + pos, chunk.size() - pos);
            break;
        }

        if (line_buf_.empty()) {
            std::string_view line(chunk.data() + pos, nl - pos);
            if (!line.empty() && line.back() == '\r') {
                line.remove_suffix(1);
            }
            process_line(line, on_event);
        } else {
            line_buf_.append(chunk.data() + pos, nl - pos);
            if (!line_buf_.empty() && line_buf_.back() == '\r') {
                line_buf_.pop_back();
            }
            process_line(line_buf_, on_event);
            clear_and_shrink_if_large(line_buf_);
        }
        pos = nl + 1;
    }
}

void SseParser::process_line(std::string_view line, const std::function<void(const SseEvent&)>& on_event) {
    if (line.empty()) {
        if (has_data_ || !cur_event_.empty()) {
            SseEvent ev;
            ev.event = cur_event_.empty() ? std::string("message") : std::move(cur_event_);
            ev.data = std::move(cur_data_);
            cur_event_.clear();
            cur_data_.clear();
            has_data_ = false;
            on_event(ev);
        }
        return;
    }

    if (line[0] == ':') {
        return; // SSE comment / keep-alive
    }

    const size_t colon = line.find(':');
    std::string_view field;
    std::string_view value;
    if (colon == std::string_view::npos) {
        field = line;
    } else {
        field = line.substr(0, colon);
        value = line.substr(colon + 1);
        if (!value.empty() && value[0] == ' ') {
            value.remove_prefix(1);
        }
    }

    if (field == "event") {
        cur_event_.assign(value);
    } else if (field == "data") {
        if (has_data_) {
            cur_data_.push_back('\n');
        }
        cur_data_.append(value);
        has_data_ = true;
    }
}

} // namespace cn::app

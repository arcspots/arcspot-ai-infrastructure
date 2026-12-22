#pragma once

#include <cmath>
#include <cstddef>
#include <cstdio>
#include <locale>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

namespace arcspot {

// Minimal streaming JSON writer: objects are indented, arrays of numbers stay
// on one line so that raw samples remain readable in a diff.
class JsonWriter {
public:
    JsonWriter() {
        out_.imbue(std::locale::classic());
        out_.precision(9);
    }

    void begin_object() { open('{'); }
    void end_object() { close('}'); }
    void begin_array() { open('['); }
    void end_array() { close(']'); }

    void key(const std::string & name) {
        separate();
        out_ << quote(name) << ": ";
        after_key_ = true;
    }

    void value(const std::string & text) { scalar(quote(text)); }
    void value(const char * text) { value(std::string(text)); }
    void null() { scalar("null"); }

    template <typename T, std::enable_if_t<std::is_arithmetic_v<T>, int> = 0>
    void value(T number) {
        separate();
        write_number(number);
    }

    void value(const std::vector<double> & numbers) {
        separate();
        out_ << '[';
        for (std::size_t i = 0; i < numbers.size(); ++i) {
            out_ << (i == 0 ? "" : ", ");
            write_number(numbers[i]);
        }
        out_ << ']';
    }

    template <typename T>
    void field(const std::string & name, const T & content) {
        key(name);
        value(content);
    }

    std::string str() const { return out_.str(); }

    static std::string quote(const std::string & text) {
        std::string quoted = "\"";
        for (const char c : text) {
            const auto byte = static_cast<unsigned char>(c);
            if (c == '"' || c == '\\') {
                quoted += '\\';
                quoted += c;
            } else if (byte < 0x20) {
                char escaped[7];
                std::snprintf(escaped, sizeof(escaped), "\\u%04x", static_cast<unsigned>(byte));
                quoted += escaped;
            } else {
                quoted += c;
            }
        }
        return quoted + '"';
    }

private:
    template <typename T>
    void write_number(T number) {
        if constexpr (std::is_floating_point_v<T>) {
            if (!std::isfinite(number)) {
                out_ << "null";
                return;
            }
        }
        out_ << number;
    }

    void scalar(const std::string & text) {
        separate();
        out_ << text;
    }

    void open(char bracket) {
        separate();
        out_ << bracket;
        empty_.push_back(true);
    }

    void close(char bracket) {
        const bool was_empty = empty_.back();
        empty_.pop_back();
        if (!was_empty) {
            newline();
        }
        out_ << bracket;
    }

    void separate() {
        if (after_key_) {
            after_key_ = false;
            return;
        }
        if (empty_.empty()) {
            return;
        }
        if (!empty_.back()) {
            out_ << ',';
        }
        empty_.back() = false;
        newline();
    }

    void newline() { out_ << '\n' << std::string(empty_.size() * 2, ' '); }

    std::ostringstream out_;
    std::vector<bool> empty_;
    bool after_key_ = false;
};

}  // namespace arcspot

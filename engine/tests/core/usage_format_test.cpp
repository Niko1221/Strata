// tests/core/usage_format_test.cpp - Verify usage() and single-arg fprintf/printf calls cannot crash on unescaped '%' (CPU).
#include <cctype>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", label);
        std::exit(1);
    }
}

bool is_ident_char(char c) {
    return std::isalnum(static_cast<unsigned char>(c)) != 0 || c == '_';
}

bool has_unescaped_percent(const std::string& lit) {
    for (size_t i = 0; i < lit.size(); ++i) {
        if (lit[i] != '%') continue;
        if (i + 1 < lit.size() && lit[i + 1] == '%') {
            ++i;
            continue;
        }
        return true;
    }
    return false;
}

// Skip whitespace, C/C++ comments, and preprocessor directive lines (e.g., #if / #endif inside concatenated literals).
size_t skip_ws_and_pp(const std::string& src, size_t i) {
    const size_t n = src.size();
    while (i < n) {
        while (i < n && std::isspace(static_cast<unsigned char>(src[i]))) ++i;
        if (i + 1 < n && src[i] == '/' && src[i + 1] == '/') {
            while (i < n && src[i] != '\n') ++i;
            continue;
        }
        if (i + 1 < n && src[i] == '/' && src[i + 1] == '*') {
            i += 2;
            while (i + 1 < n && !(src[i] == '*' && src[i + 1] == '/')) ++i;
            if (i + 1 < n) i += 2;
            continue;
        }
        if (i < n && src[i] == '#') {
            while (i < n && src[i] != '\n') {
                if (src[i] == '\\' && i + 1 < n && src[i + 1] == '\n') i += 2;
                else ++i;
            }
            continue;
        }
        break;
    }
    return i;
}

// Parse one C++ double-quoted string literal starting at src[i] == '"'.
bool parse_string_literal(const std::string& src, size_t& i, std::string& out) {
    if (i >= src.size() || src[i] != '"') return false;
    ++i;
    while (i < src.size()) {
        const char c = src[i++];
        if (c == '\\') {
            if (i < src.size()) out.push_back(src[i++]);
            continue;
        }
        if (c == '"') return true;
        out.push_back(c);
    }
    return false;
}

// Return 1-based line numbers of single-argument fprintf(stderr/stdout, "...") or printf("...") calls
// outside comments and string literals that contain an unescaped '%'.
std::vector<int> find_bad_single_arg_print_lines(const std::string& src) {
    std::vector<int> bad_lines;
    const size_t n = src.size();
    auto line_of = [&](size_t pos) {
        int line = 1;
        for (size_t k = 0; k < pos && k < n; ++k)
            if (src[k] == '\n') ++line;
        return line;
    };

    size_t i = 0;
    while (i < n) {
        // Skip line comments, block comments, string literals, and char literals at top level.
        if (i + 1 < n && src[i] == '/' && src[i + 1] == '/') {
            i += 2;
            while (i < n && src[i] != '\n') ++i;
            continue;
        }
        if (i + 1 < n && src[i] == '/' && src[i + 1] == '*') {
            i += 2;
            while (i + 1 < n && !(src[i] == '*' && src[i + 1] == '/')) ++i;
            if (i + 1 < n) i += 2;
            continue;
        }
        if (src[i] == '"') {
            std::string ignored;
            if (!parse_string_literal(src, i, ignored)) break;
            continue;
        }
        if (src[i] == '\'') {
            ++i;
            while (i < n) {
                if (src[i] == '\\' && i + 1 < n) { i += 2; continue; }
                if (src[i++] == '\'') break;
            }
            continue;
        }
        if (!is_ident_char(src[i])) {
            ++i;
            continue;
        }

        const size_t id_start = i;
        while (i < n && is_ident_char(src[i])) ++i;
        const size_t id_len = i - id_start;
        const bool is_fprintf = (id_len == 7 && src.compare(id_start, 7, "fprintf") == 0);
        const bool is_printf = (id_len == 6 && src.compare(id_start, 6, "printf") == 0);
        if (!is_fprintf && !is_printf) continue;

        size_t j = skip_ws_and_pp(src, i);
        if (j >= n || src[j] != '(') continue;
        j = skip_ws_and_pp(src, j + 1);
        if (is_fprintf) {
            const bool is_err = (j + 6 <= n && src.compare(j, 6, "stderr") == 0 &&
                                 (j + 6 == n || !is_ident_char(src[j + 6])));
            const bool is_out = (j + 6 <= n && src.compare(j, 6, "stdout") == 0 &&
                                 (j + 6 == n || !is_ident_char(src[j + 6])));
            if (!is_err && !is_out) continue;
            j = skip_ws_and_pp(src, j + 6);
            if (j >= n || src[j] != ',') continue;
            j = skip_ws_and_pp(src, j + 1);
        }
        if (j >= n || src[j] != '"') continue;

        std::string joined;
        while (j < n && src[j] == '"') {
            if (!parse_string_literal(src, j, joined)) break;
            j = skip_ws_and_pp(src, j);
        }
        // Only single-argument format calls (immediately closed by ')') lack variadic arguments.
        if (j < n && src[j] == ')' && has_unescaped_percent(joined)) {
            bad_lines.push_back(line_of(id_start));
        }
        i = j;
    }
    return bad_lines;
}

}  // namespace

int main() {
    // Self-check the scanner on synthetic cases so regressions cannot pass vacuously.
    check(find_bad_single_arg_print_lines("std::fprintf(stderr, \"Decode about 3% slower\\n\");").size() == 1,
          "scanner catches unescaped % in single-arg fprintf");
    check(find_bad_single_arg_print_lines("std::printf(\"Decode about 3% slower\\n\");").size() == 1,
          "scanner catches unescaped % in single-arg printf");
    check(find_bad_single_arg_print_lines("std::fprintf(stderr, \"a\\n\"\n#ifdef FOO\n\"3% slower\\n\"\n#endif\n);").size() == 1,
          "scanner catches unescaped % across #ifdef-split string literals");
    check(find_bad_single_arg_print_lines("// std::fprintf(stderr, \"Decode about 3% slower\\n\");\n"
                                          "/* std::printf(\"5% faster\\n\"); */\n"
                                          "const char* doc = \"std::fprintf(stderr, \\\"3%\\\");\";\n").empty(),
          "scanner ignores comments and string literals");
    check(find_bad_single_arg_print_lines("std::fprintf(stderr, \"Decode about 3%% slower\\n\");\n"
                                          "std::printf(\"Decode about 3%% slower\\n\");\n").empty(),
          "scanner allows escaped %% in single-arg fprintf and printf");
    check(find_bad_single_arg_print_lines("std::fprintf(stderr, \"value=%d\\n\", x);\n"
                                          "std::printf(\"value=%d\\n\", x);\n").empty(),
          "scanner allows multi-arg fprintf and printf with format specifiers");
    check(find_bad_single_arg_print_lines("std::fputs(\"Decode about 3% slower\\n\", stderr);").empty(),
          "scanner allows literal % in fputs");

    std::ifstream in("src/program/generate.cpp");
    check(static_cast<bool>(in), "open src/program/generate.cpp from engine source dir");
    std::ostringstream buf;
    buf << in.rdbuf();
    const std::string src = buf.str();

    const size_t u0 = src.find("void usage() {");
    check(u0 != std::string::npos, "find void usage() in generate.cpp");
    const size_t u1 = src.find("\n}\n", u0);
    check(u1 != std::string::npos, "find end of void usage()");
    const std::string usage_body = src.substr(u0, u1 - u0 + 2);

    check(usage_body.find("std::fputs(") != std::string::npos, "usage() writes literal help text via std::fputs");
    check(usage_body.find("fprintf(") == std::string::npos, "usage() does not pass help text as a printf format string");
    check(usage_body.find("Decode about 3% slower") != std::string::npos, "usage() keeps literal '3%' help text");
    check(usage_body.find("%%") == std::string::npos, "usage() has no leftover printf-escaped '%%' under fputs");

    const std::vector<int> bad = find_bad_single_arg_print_lines(src);
    if (!bad.empty()) {
        for (int ln : bad)
            std::fprintf(stderr, "unescaped '%%' in single-argument fprintf/printf at src/program/generate.cpp:%d\n", ln);
    }
    check(bad.empty(), "no single-argument fprintf or printf in generate.cpp has an unescaped '%'");

    std::printf("usage_format_test: %d checks passed\n", checks);
    return 0;
}

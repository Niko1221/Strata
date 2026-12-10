// tools/vision/own/video_reader.cpp - see video_reader.h
#include "video_reader.h"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#endif

namespace strata_vit {

namespace {

std::string tool_path(const std::string& dir, const char* name) {
    if (dir.empty()) return name;   // PATH
    std::string p = dir;
    if (p.back() != '/' && p.back() != '\\') p += '/';
    p += name;
#ifdef _WIN32
    p += ".exe";
#endif
    return p;
}

// one argument for the shell that popen starts
std::string quoted(const std::string& a) {
#ifdef _WIN32
    return "\"" + a + "\"";   // a Windows path cannot hold a double quote
#else
    std::string q = "'";
    for (char c : a) q += c == '\'' ? std::string("'\\''") : std::string(1, c);
    return q + "'";
#endif
}

std::FILE* open_pipe(const std::string& cmd, bool binary) {
#ifdef _WIN32
    // cmd.exe /c strips the outer quotes of a line that starts with one: the whole line in one more pair keeps the program's own quotes
    const std::string line = "\"" + cmd + "\"";
    const int n = MultiByteToWideChar(CP_UTF8, 0, line.c_str(), -1, nullptr, 0);
    if (n <= 0) return nullptr;
    std::wstring w((size_t) n, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, line.c_str(), -1, &w[0], n);
    return _wpopen(w.c_str(), binary ? L"rb" : L"rt");
#else
    (void) binary;
    return popen(cmd.c_str(), "r");
#endif
}

void close_pipe(std::FILE* f) {
#ifdef _WIN32
    _pclose(f);
#else
    pclose(f);
#endif
}

double rational(const char* s) {
    int num = 0, den = 0;
    if (std::sscanf(s, "%d/%d", &num, &den) == 2) return den > 0 ? (double) num / den : 0.0;
    return std::atof(s);
}

}  // namespace

bool VideoReader::probe(const std::string& path, const std::string& ffmpeg_dir, VideoInfo& info, std::string& err) {
    close();
    path_ = path;
    dir_ = ffmpeg_dir;
    info_ = VideoInfo{};
    const std::string cmd = quoted(tool_path(dir_, "ffprobe")) +
                            " -v quiet -select_streams v:0 -show_entries "
                            "stream=width,height,r_frame_rate,avg_frame_rate,nb_frames,duration:stream_side_data=rotation:stream_tags=rotate:format=duration"
                            " -of default=noprint_wrappers=1 " + quoted(path);
    std::FILE* f = open_pipe(cmd, false);
    if (!f) { err = "cannot start ffprobe (is ffmpeg installed?)"; return false; }
    int w = 0, h = 0, rotation = 0, n_frames = -1;
    double r_fps = 0, avg_fps = 0, duration = -1;
    char line[512];
    while (std::fgets(line, sizeof line, f)) {
        char* eq = std::strchr(line, '=');
        if (!eq) continue;
        *eq = '\0';
        const char* key = line;
        char* val = eq + 1;
        val[std::strcspn(val, "\r\n")] = '\0';
        if (std::strcmp(val, "N/A") == 0 || !*val) continue;
        if (!std::strcmp(key, "width")) w = std::atoi(val);
        else if (!std::strcmp(key, "height")) h = std::atoi(val);
        else if (!std::strcmp(key, "r_frame_rate")) r_fps = rational(val);
        else if (!std::strcmp(key, "avg_frame_rate")) avg_fps = rational(val);
        else if (!std::strcmp(key, "nb_frames")) n_frames = std::atoi(val);
        else if (!std::strcmp(key, "duration") && duration <= 0) duration = std::atof(val);   // the stream's, else the container's
        else if (!std::strcmp(key, "rotation") || !std::strcmp(key, "TAG:rotate")) rotation = std::atoi(val);
    }
    close_pipe(f);
    const double fps = r_fps > 0 && r_fps < 1000 ? r_fps : avg_fps;
    if (w <= 0 || h <= 0 || fps <= 0) { err = "ffprobe found no video stream (is ffmpeg installed?)"; return false; }
    if (duration <= 0 && n_frames > 0) duration = n_frames / fps;
    // ffmpeg turns a rotated stream upright: a quarter turn swaps the sides
    if (std::abs(rotation) % 180 == 90) std::swap(w, h);
    info_.w = w;
    info_.h = h;
    info_.native_fps = fps;
    info_.duration = duration > 0 ? duration : -1;
    info = info_;
    return true;
}

bool VideoReader::start(double fps, std::string& err) {
    close();
    if (info_.w <= 0) { err = "the video was not probed"; return false; }
    char vf[96];
    // the scale to the probed size is a no-op for a stream ffprobe read right; for one it did not, the frames still have the size read here
    std::snprintf(vf, sizeof vf, "fps=%.6f,scale=%d:%d", fps, info_.w, info_.h);
    const std::string cmd = quoted(tool_path(dir_, "ffmpeg")) + " -nostdin -loglevel error -i " + quoted(path_) + " -an -vf " + vf +
                            " -f rawvideo -pix_fmt rgb24 pipe:1";
    pipe_ = open_pipe(cmd, true);
    if (!pipe_) { err = "cannot start ffmpeg (is ffmpeg installed?)"; return false; }
    return true;
}

bool VideoReader::next(ImageU8& frame) {
    if (!pipe_) return false;
    const size_t n = (size_t) info_.w * info_.h * 3;
    frame.w = info_.w;
    frame.h = info_.h;
    frame.rgb.resize(n);
    size_t got = 0;
    while (got < n) {
        const size_t r = std::fread(frame.rgb.data() + got, 1, n - got, pipe_);
        if (r == 0) { close(); return false; }   // the end (a partial frame is dropped)
        got += r;
    }
    return true;
}

void VideoReader::close() {
    if (pipe_) {
        close_pipe(pipe_);   // ffmpeg ends at its next write when it was not done
        pipe_ = nullptr;
    }
}

}  // namespace strata_vit

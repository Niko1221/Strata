// tools/vision/own/video_reader.h - a video's frames from ffmpeg, for ENCV (see own_reader.h).
//
// ffprobe gives the size (turned by the stream's rotation, as ffmpeg turns the frames), the frame rate and the length; ffmpeg then
// sends the frames at the asked rate as raw RGB through a pipe (its fps filter: output frame k is the source frame at about (k + 0.5) / fps).
// Both run from `ffmpeg_dir`, or from PATH when it is empty.
#pragma once

#include "image_prep.h"

#include <cstdio>
#include <string>

namespace strata_vit {

struct VideoInfo {
    int w = 0, h = 0;           // the frames' size as ffmpeg sends them
    double native_fps = 0;      // the stream's own rate
    double duration = -1;       // seconds, -1 when unknown
};

class VideoReader {
public:
    VideoReader() = default;
    VideoReader(const VideoReader&) = delete;
    VideoReader& operator=(const VideoReader&) = delete;
    ~VideoReader() { close(); }

    // ffprobe the file; false and `err` when it is not a video ffprobe reads (or ffprobe is missing)
    bool probe(const std::string& path, const std::string& ffmpeg_dir, VideoInfo& info, std::string& err);
    // start ffmpeg at `fps` frames per second (after probe)
    bool start(double fps, std::string& err);
    // the next frame; false at the end of the video (or when ffmpeg stopped)
    bool next(ImageU8& frame);
    void close();

private:
    std::string path_, dir_;
    VideoInfo info_;
    std::FILE* pipe_ = nullptr;
};

}  // namespace strata_vit

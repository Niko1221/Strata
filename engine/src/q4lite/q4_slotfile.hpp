// src/q4lite/q4_slotfile.hpp - the file helpers of the slot files (Q4Engine::slot_save / slot_restore): UTF-8 paths on Windows, private files on POSIX, the rename over an old file.
#pragma once

#include <cstdio>
#include <string>

namespace strata::q4lite::slotfile {
// mode "wb" | "rb".  POSIX: the file is created with mode 0600 and a link is never followed, as the Flash-Next session files do
FILE* open_utf8(const std::string& path, const char* mode);
bool rename_over(const std::string& from, const std::string& to);   // replaces `to` (written through to the disk on Windows)
void remove_utf8(const std::string& path);
}  // namespace strata::q4lite::slotfile

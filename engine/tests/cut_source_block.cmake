# cmake -DIN=<source> -DOUT=<file> "-DFROM=<text>" -P cut_source_block.cmake
# Writes the block of IN that opens with FROM, up to the closing brace at the same indentation, unchanged: a test includes the
# serve loop's own code instead of a copy of it.  Stops the build when FROM is not there exactly once.
file(READ "${IN}" text)
string(FIND "${text}" "${FROM}" first)
string(FIND "${text}" "${FROM}" last REVERSE)
if(first EQUAL -1 OR NOT first EQUAL last)
  message(FATAL_ERROR "${IN}: expected exactly once: ${FROM}")
endif()
string(SUBSTRING "${text}" 0 ${first} before)
string(FIND "${before}" "\n" line REVERSE)
string(SUBSTRING "${before}" ${line} -1 close)   # the line break and the indentation
string(APPEND close "}")
string(SUBSTRING "${text}" ${first} -1 text)
string(FIND "${text}" "${close}" end)
if(end EQUAL -1)
  message(FATAL_ERROR "${IN}: no end of the block that opens with: ${FROM}")
endif()
string(LENGTH "${close}" length)
math(EXPR end "${end} + ${length}")
string(SUBSTRING "${text}" 0 ${end} text)
file(WRITE "${OUT}" "${text}\n")

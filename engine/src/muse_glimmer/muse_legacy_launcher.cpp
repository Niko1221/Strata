// Retired research binaries cannot consume an exclusive model handle.
#include <cstdio>
int main() {
    std::fputs("Legacy Muse runner retired. Use the current engine-local/strata.exe.\n", stderr);
    return 75;
}

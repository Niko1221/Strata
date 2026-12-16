"""Linux CPU regression: python3 engine/tests/core/test_emulate_glibc.py"""
import os
from pathlib import Path
import subprocess
import tempfile

INCLUDE = Path(__file__).resolve().parents[2] / 'include'
PROBE = r'''
#include "strata/core/emulate.hpp"
#include <cassert>
#include <cstring>
#include <cstdio>
#ifdef GLOBAL
extern "C" const char* volta_forever_version() { return "global"; }
#endif
static int calls;
extern "C" void* __real_dlopen(const char*, int);
extern "C" void* __wrap_dlopen(const char* name, int flags) {
    assert(std::strcmp(name, "libcuda.so.1") == 0);
    assert(flags == (calls == 0 ? RTLD_LAZY | RTLD_NOLOAD : RTLD_LAZY | RTLD_LOCAL));
    ++calls;
    return __real_dlopen("./fixture.so", flags);
}
int main(int argc, char** argv) {
    assert(argc == 4 && RTLD_DEFAULT == nullptr);
    void* local = nullptr;
    if (std::atoi(argv[2]) == 1) {
        local = __real_dlopen("./fixture.so", RTLD_NOW | RTLD_LOCAL);
        assert(local);
    }
#ifdef GLOBAL
    assert(dlsym(RTLD_DEFAULT, "volta_forever_version"));
#else
    assert(!dlsym(RTLD_DEFAULT, "volta_forever_version"));
#endif
    const char* version = strata::volta_forever_version();
    if (local) dlclose(local);
    int cc = strata::cc_of(7, 5);
    std::printf("marker='%s' calls=%d cc=%d\n", version, calls, cc);
    return std::strcmp(version, argv[1]) || calls != std::atoi(argv[2]) || cc != std::atoi(argv[3]) ||
           strata::cc_of(7, 5, false) != 75 || strata::cc_of(8, 6) != (strata::emulated_cc() ? 75 : 86);
}
'''


def main():
    with tempfile.TemporaryDirectory() as root:
        env = {'PATH': os.defpath, 'TMPDIR': root}

        def build(name, source, *flags):
            subprocess.run(['g++', '-std=c++17', '-Wall', '-Wextra', '-Werror', '-I', INCLUDE,
                            *flags, '-x', 'c++', '-', '-ldl', '-o', name], input=source,
                           text=True, cwd=root, env=env, check=True)

        def run(binary, marker, calls, cc, **extra):
            subprocess.run(['./' + binary, marker, str(calls), str(cc)], cwd=root,
                           env={**env, **extra}, check=True)

        flags = ('-rdynamic', '-Wl,--wrap=dlopen')
        build('global', PROBE, '-DGLOBAL', *flags)
        build('plain', PROBE, *flags)
        build('fixture.so', 'extern "C" int unrelated() { return 0; }', '-shared', '-fPIC')
        run('plain', '', 2, 75)
        run('global', 'global', 0, 70)
        run('global', 'global', 0, 75, STRATA_EMULATE_CC='75')
        for value, expected in [('nullptr', ''), ('""', ''), ('"local"', 'local')]:
            build('fixture.so', 'extern "C" const char* volta_forever_version() { return ' + value + '; }',
                  '-shared', '-fPIC')
            run('plain', expected, 2, 70 if expected else 75)
        run('plain', 'local', 1, 70)
        run('global', 'global', 0, 70)


if __name__ == '__main__':
    main()

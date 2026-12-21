// The strata-glimmer executable is the library's CLI entry; the single `strata` binary calls the same function.
namespace strata::glimmer { int run_cli(int argc, char** argv); }
int main(int argc, char** argv) { return strata::glimmer::run_cli(argc, argv); }

// Standalone strata-glimmer entry point; single-binary `strata` calls the same run_cli().
namespace strata::glimmer {
int run_cli(int argc, char** argv);
} // namespace strata::glimmer

int main(int argc, char** argv) {
    return strata::glimmer::run_cli(argc, argv);
}

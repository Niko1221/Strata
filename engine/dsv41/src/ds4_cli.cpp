// Compatibility entry point for standalone DSV41 packages.
int strata_dsv41_run(int argc, char** argv);
int main(int argc, char** argv) { return strata_dsv41_run(argc, argv); }

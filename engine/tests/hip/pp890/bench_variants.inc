// variants of path B: launchers over pp890::Cfg<...> (and the first kernel, iq3s_kernel, as "v1")
struct LaunchArgs {
    const Batch* b; const NativeGeom* geo; const Tables* tb;
};
struct Variant {
    std::string name;
    int tpi;     // 64-row tiles per item
    int bm;      // weight rows per block
    int nt;      // threads
    int lds;     // shared bytes of the tiles (informational)
    bool check;  // a variant whose products are meaningful (the DIAG ones are not checked)
    void (*gu)(unsigned, const LaunchArgs&, const _Float16*, const int32_t*, _Float16*);
    void (*d)(unsigned, const LaunchArgs&, bool, const _Float16*, float*);
};
template <class C, int DIAG>
void gen_gu(unsigned grid, const LaunchArgs& a, const _Float16* x, const int32_t* src, _Float16* h) {
    pp890::gen_kernel<C, pp890::Iq3sDec, true, false, DIAG><<<grid, C::NT>>>(*a.b, *a.geo, *a.tb, x, src, h, nullptr);
}
template <class C, int DIAG>
void gen_d(unsigned grid, const LaunchArgs& a, bool d16, const _Float16* h, float* dm) {
    if (d16) pp890::gen_kernel<C, pp890::Iq3sDec, false, true, DIAG><<<grid, C::NT>>>(*a.b, *a.geo, *a.tb, h, nullptr, nullptr, dm);
    else pp890::gen_kernel<C, pp890::Iq3sDec, false, false, DIAG><<<grid, C::NT>>>(*a.b, *a.geo, *a.tb, h, nullptr, nullptr, dm);
}
void v1_gu(unsigned grid, const LaunchArgs& a, const _Float16* x, const int32_t* src, _Float16* h) {
    pp890::iq3s_kernel<true, false><<<grid, pp890::THREADS>>>(*a.b, *a.geo, *a.tb, x, src, h, nullptr);
}
void v1_d(unsigned grid, const LaunchArgs& a, bool d16, const _Float16* h, float* dm) {
    if (d16) pp890::iq3s_kernel<false, true><<<grid, pp890::THREADS>>>(*a.b, *a.geo, *a.tb, h, nullptr, nullptr, dm);
    else pp890::iq3s_kernel<false, false><<<grid, pp890::THREADS>>>(*a.b, *a.geo, *a.tb, h, nullptr, nullptr, dm);
}
template <class C, int DIAG = 0>
Variant make_var(const char* name) { return Variant{name, C::TPI, C::BMr, C::NT, C::LDS_BYTES, DIAG == 0, gen_gu<C, DIAG>, gen_d<C, DIAG>}; }
std::vector<Variant> all_variants() {
    std::vector<Variant> v;
    v.push_back(Variant{"v1 (h11p-like 128x128 BK64 1buf, 8w 32x64)", 2, 128, 256, 36864, true, v1_gu, v1_d});
    v.push_back(make_var<pp890::Cfg<4, 2, 2, 4, 32, 2>>("g 8w(4x2) wave 32x64 BK32 2buf"));
    v.push_back(make_var<pp890::Cfg<4, 2, 2, 4, 64, 1>>("g 8w(4x2) wave 32x64 BK64 1buf"));
    v.push_back(make_var<pp890::Cfg<2, 2, 4, 4, 32, 2>>("g 4w(2x2) wave 64x64 BK32 2buf"));
    v.push_back(make_var<pp890::Cfg<2, 2, 4, 4, 64, 1>>("g 4w(2x2) wave 64x64 BK64 1buf"));
    v.push_back(make_var<pp890::Cfg<4, 1, 2, 4, 32, 2>>("g 4w(4x1) wave 32x64, tokens 64, BK32 2buf"));
    v.push_back(make_var<pp890::Cfg<4, 1, 2, 4, 64, 1>>("g 4w(4x1) wave 32x64, tokens 64, BK64 1buf"));
    v.push_back(make_var<pp890::Cfg<8, 2, 2, 4, 64, 1>>("g 16w(8x2) wave 32x64, 256 wrows x 128 tok BK64 1buf"));
    v.push_back(make_var<pp890::Cfg<8, 2, 2, 4, 32, 1>>("g 16w(8x2) wave 32x64, 256 wrows x 128 tok BK32 1buf"));
    v.push_back(make_var<pp890::Cfg<4, 4, 2, 4, 64, 1>>("g 16w(4x4) wave 32x64, 128 wrows x 256 tok BK64 1buf"));
    v.push_back(make_var<pp890::Cfg<4, 2, 2, 4, 32, 2>, 1>("DIAG no-decode  8w(4x2) 32x64 BK32 2buf"));
    v.push_back(make_var<pp890::Cfg<4, 2, 2, 4, 32, 2>, 2>("DIAG no-wmma    8w(4x2) 32x64 BK32 2buf"));
    v.push_back(make_var<pp890::Cfg<4, 2, 2, 4, 32, 2>, 3>("DIAG no-actload 8w(4x2) 32x64 BK32 2buf"));
    v.push_back(make_var<pp890::Cfg<4, 2, 2, 4, 32, 2>, 4>("DIAG no-epilog  8w(4x2) 32x64 BK32 2buf"));
    return v;
}

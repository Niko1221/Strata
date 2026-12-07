#include "strata/core/pcie_evidence_tuner.hpp"
#include <cstdio>
#include <cstdlib>
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "check failed at %d: %s\n", __LINE__, #x); std::exit(1); } } while (false)
#include <cmath>
using T = strata::core::PcieEvidenceTuner;
static T::Sample sample(double decode=1000, double prompt=1000) {
    return {100000, 2048, 200, 150, 200, 9800, 10000, 50, prompt, decode};
}
static bool eq(double a,double b) { return std::fabs(a-b)<0.001; }
int main() {
    T t; double share=.40; T::Decision d{};
    { T offered; offered.offer(.20); double v=.40; T::Decision x{};
      for(int i=0;i<8;++i) { x=offered.observe(sample(),v,.95,true); v=x.share; }
      CHECK(x.event==T::Event::Trial && eq(v,.35));
      offered.offer(.90); // a live trial must not be changed underneath its measurements
      x=offered.observe(sample(1100),v,.95,true); CHECK(x.event==T::Event::Rejected && eq(x.share,.40)); }

    for (int i=0;i<7;++i) { d=t.observe(sample(),share,.95,true); CHECK(d.event==T::Event::None); }
    d=t.observe(sample(),share,.95,true); CHECK(d.event==T::Event::Trial && eq(d.share,.45)); share=d.share;
    // Candidate looks faster, but one request alone is never accepted.
    d=t.observe(sample(900,990),share,.95,true); CHECK(d.event==T::Event::Baseline && eq(d.share,.40)); share=d.share;
    for (int pair=1;pair<3;++pair) {
        d=t.observe(sample(),share,.95,true); CHECK(d.event==T::Event::Trial); share=d.share;
        d=t.observe(sample(900,990),share,.95,true); share=d.share;
        CHECK(d.event==(pair==2 ? T::Event::Accepted : T::Event::Baseline));
    }
    CHECK(eq(share,.45));
    // A faster decode cannot conceal a prefill regression.
    for(int i=0;i<8;++i) { d=t.observe(sample(),share,.95,true); share=d.share; }
    CHECK(d.event==T::Event::Trial);
    d=t.observe(sample(900,1050),share,.95,true); CHECK(d.event==T::Event::Rejected && eq(d.share,.45)); share=d.share;
    // Incomparable prompts, cancellation and explicit overrides abort, not adopt.
    for(int i=0;i<8;++i) { d=t.observe(sample(),share,.95,true); share=d.share; }
    auto different=sample(800); different.context=200000;
    d=t.observe(different,share,.95,true); CHECK(d.event==T::Event::Aborted && eq(d.share,.45)); share=d.share;
    for(int i=0;i<8;++i) { d=t.observe(sample(),share,.95,true); share=d.share; }
    d=t.observe(sample(),share,.95,false); CHECK(d.event==T::Event::Aborted && eq(d.share,.45));
}

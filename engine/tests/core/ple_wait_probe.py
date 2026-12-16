from pathlib import Path
import subprocess
p = Path(__file__).resolve().parents[2] / 'src/core/verify.cpp'
s = p.read_text(encoding='utf8').split('bool Verifier::run(int T,',1)[1]
def region(start,end):
    i=s.index(start)
    return s[i:s.index(end,i)]
early=region('if (!pre && ar_on() && !test_stall && (early_ple_flag_mode()', 'static const bool probe_on')
late=region('if (ar_on() && !test_stall) {', 'for (int64_t k = 0; k < steps; ++k)')
first=region('if (k == 0 && do_ple) {', 'if (!(test_stall && k + 1 == steps))')
cpp = r"""
#include <atomic>
#include <chrono>
#include <cassert>
#include <cstdint>
#include <cstdio>
using Clock=std::chrono::steady_clock;
int main(){
 int n=0;
 for(int pre:{0,1}) for(int ar:{0,1}) for(int mode:{0,1,2}) for(int graph_launched:{0,1})
 for(int do_ple:{0,1}) for(int fail:{0,1}) for(int drained:{0,1}) for(int T:{1,8}) {
  int calls=0,releases=0,err=0,ple_rows=0,ms_host=0;
  bool flag_raised=false,test_stall=false,peer_autonomous_=false,live=pre;
  uint32_t word=0,*flag=&word,*h_flag_=flag;
  auto ar_on=[&]{return ar;}; auto early_ple_flag_mode=[&]{return mode;};
  auto strata_store_fence=[]{}; auto ms_since=[](auto){return 0;};
  auto stage_ple_rows=[&](int,int t,int& e){assert(t==T);++calls;e=fail;return !fail;};
  auto release_gpu_waits=[&](int ms){assert(live && ms==5000 && !word);++releases;word=UINT32_MAX;return drained;};
  bool ok=[&]()->bool {
   EARLY
   live=true;
   LATE
   for(int k=0;k<2;++k){ FIRST *flag=k+1; }
   return true;
  }();
  bool before=!pre && ar && (mode==1 || (mode==2 && !graph_launched));
  assert(calls==do_ple && ok==!(do_ple && fail) && err==!ok);
  assert(releases==(!ok && !before));
  assert(word==(ok?(ar?1u:2u):(before?0u:UINT32_MAX)));
  ++n;
 }
 printf("%d CPU branch cases passed\n",n);
}
""".replace('EARLY',early).replace('LATE',late).replace('FIRST',first)
Path('ple_probe.cpp').write_text(cpp,encoding='utf8')
subprocess.run(['cl','/nologo','/std:c++20','/EHsc','ple_probe.cpp'],check=True)
subprocess.run(['./ple_probe.exe'],check=True)

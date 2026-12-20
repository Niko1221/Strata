// Included after Rank, used only in the opt-in one-device comparison.
// Layer 0 packed weights. Identical bounded BF16 inputs for all methods.
__global__ void sample(B* x){
    unsigned i=blockIdx.x*256+threadIdx.x;
    unsigned h=(i*747796405u+2891336453u);
    h=((h>>((h>>28)+4))^h)*277803737u;
    x[i]=B((int(h%2049)-1024)/512.f);
}
void bench_wide(Rank& r){
    require(r.n==1&&r.batch==512,"prefill benchmark needs one device, M512");
    auto st=r.stream;
    auto& a=r.layers[0];
    auto& z=r.w;
    cudaEvent_t begin,end;CU(cudaEventCreate(&begin));CU(cudaEventCreate(&end));
    sample<<<512*I/256,256,0,st>>>(z.x);
    using Method=prefill::Method;
    std::vector<std::tuple<string,Method,int>> methods={
        {"blocks",Method::Blocks,64},{"64x64",Method::Exact,64},{"64x128",Method::Exact,128},{"join",Method::Exact,32}};
    if(env("GLIMMER_PP_LT",0)){
        methods.emplace_back("bf16",Method::LtBF16,128);
        methods.emplace_back("fp16",Method::LtHalf,128);
        methods.emplace_back("fp16f",Method::LtHalfFloat,128);
    }
    cout<<"m,op,method,us,tops,diff,elements,absmax,rms,nonfinite\n";
    for(int rows:{256,512})for(string name:{"q","swiglu","o","down","o16","down16"}){
        bool pair=name=="swiglu",a8=name.find("16")==string::npos;
        l::Job j;
        j.w[0]=name=="q"?a.q:pair?a.g:name[0]=='o'?a.o:a.down;
        j.m=rows;
        int k=j.w[0].l.k,n=j.w[0].l.n;
        if(a8){
            j.a={z.z.a,z.z.scale,z.z.sum};
            for(int i=0;i<rows;i+=128){
                l::A8 part{j.a.a+i*k,j.a.scale+i,j.a.sums+i*(k/256)};
                CU(l::quantize(z.x+i*k,128,k,0,part,nullptr,nullptr,st));
            }
            j.split=pair?1:4;j.compact=!pair;j.quarters=!pair&&name!="q";j.half_sums=r.halves;
        }else{
            j.x=z.x;j.split=k==I?2:8;
        }
        if(pair){j.count=2;j.swiglu=j.single_silu=true;j.w[1]=a.u;}
        j.rounded=z.g;
        std::vector<B> ref(rows*n),host(rows*n);
        for(auto& [tag,mode,tile]:methods){
            prefill::Linear op(mode,tile);
            auto run=[&]{CU(op.run(j,r.scratch,r.size,st));};
            run();run();r.sync();
            std::unique_ptr<Graph> graph;
            r.capture(graph,run);
            constexpr int it=12;
            CU(cudaEventRecord(begin,st));
            for(int i=0;i<it;i++)CU(graph->replay(st));
            CU(cudaEventRecord(end,st));r.sync();
            float ms;CU(cudaEventElapsedTime(&ms,begin,end));
            double us=ms*1000./it;
            CU(cudaMemcpy(host.data(),z.g,host.size()*2,cudaMemcpyDeviceToHost));
            if(mode==Method::Blocks)ref=host;
            int diff=0,bad=0;double worst=0,sq=0;
            for(size_t i=0;i<host.size();i++){
                double d=std::abs(double(float(ref[i]))-float(host[i]));
                if(!std::isfinite(d))bad++;
                diff+=std::memcmp(&ref[i],&host[i],2)!=0;
                worst=std::max(worst,d);sq+=d*d;
            }
            cout<<rows<<","<<name<<","<<tag<<","<<us<<","<<(2.*rows*k*n*j.count/us/1.e6)
                <<","<<diff<<","<<host.size()<<","<<worst<<","<<std::sqrt(sq/host.size())<<","<<bad<<std::endl;
        }
    }
    cudaEventDestroy(begin);cudaEventDestroy(end);
}

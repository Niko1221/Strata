// A dense, single-block oracle for the 16-token CUDA attention fixtures.
// WMMA on CPU-decoded Q,K,V. No ring, grouped flash tile, packed KV,
// partial merge, or fused quantization. Materialize QK and numerator.
namespace proof {
namespace wm=nvcuda::wmma;

__global__ void direct(const B* q,const B* k,const B* v,const B* gate,B* out) {
    int h=blockIdx.x,l=threadIdx.x;
    __shared__ __align__(32) float scores[16][16],y[16][128],den[16];
    __shared__ __align__(32) B p[2][16][16];
    using A=wm::fragment<wm::matrix_a,16,16,16,B,wm::row_major>;
    using D=wm::fragment<wm::accumulator,16,16,16,float>;
    D dot;
    wm::fill_fragment(dot,0.f);
    for(int col=0;col<128;col+=16){
        A left;
        wm::fragment<wm::matrix_b,16,16,16,B,wm::col_major> right;
        wm::load_matrix_sync(left,q+128*h+col,4096);
        wm::load_matrix_sync(right,k+128*(h/16)+col,256);
        wm::mma_sync(dot,left,right,dot);
    }
    wm::store_matrix_sync(&scores[0][0],dot,16,wm::mem_row_major);
    __syncwarp();
    if(l<16){
        float mx=-INFINITY,e[16],s[4]={};
        for(int j=0;j<=l;j++)mx=fmaxf(mx,scores[l][j]);
        for(int j=0;j<16;j++){
            e[j]=j<=l?expf(__fmul_rn(scores[l][j],0.08838834764831845f)-
                             __fmul_rn(mx,0.08838834764831845f)):0.f;
            s[j%8/2]+=e[j];
            p[0][l][j]=B(e[j]);
            p[1][l][j]=B(e[j]-float(p[0][l][j]));
        }
        den[l]=(s[0]+s[1])+(s[2]+s[3]);
    }
    __syncwarp();
    for(int c=0;c<128;c+=16){
        D d;
        wm::fill_fragment(d,0.f);
        wm::fragment<wm::matrix_b,16,16,16,B,wm::row_major> right;
        wm::load_matrix_sync(right,v+128*(h/16)+c,256);
        for(int j=0;j<2;j++){
            A left;
            wm::load_matrix_sync(left,&p[j][0][0],16);
            wm::mma_sync(d,left,right,d);
        }
        wm::store_matrix_sync(&y[0][c],d,128,wm::mem_row_major);
    }
    __syncwarp();
    for(int j=l;j<16*128;j+=32){
        int r=j/128,i=r*4096+h*128+j%128;
        out[i]=B(float(B(y[r][j%128]/den[r]))*float(B(1.f/(1.f+expf(-float(gate[i]))))));
    }
}

// CPU implementation of the 512-lane reduction, including both BF16 roundings.
inline vector<B> norm_rows(vector<B> hidden,const vector<B>& branch,
                           const vector<B>& post,const vector<B>& pre) {
    for(int row=0;row<16;row++){
        auto rms=[&](const B* x,float eps){
            float t[512]={};
            for(int i=0;i<6656;i++)t[i%512]+=float(x[i])*float(x[i]);
            for(int w=0;w<16;w++){
                auto* a=t+32*w;
                for(int step=16;step;step/=2)
                    for(int i=0;i<step;i++)a[i]+=a[i+step];
                t[w]=a[0];
            }
            for(int step=8;step;step/=2)
                for(int i=0;i<step;i++)t[i]+=t[i+step];
            return 1.f/sqrtf(t[0]/6656.f+eps);
        };
        auto* x=hidden.data()+row*6656;
        auto* y=branch.data()+row*6656;
        float a=rms(y,1e-8f);
        for(int i=0;i<6656;i++){
            B z=B(float(y[i])*a*float(B(1.f+float(post[i]))));
            x[i]=B(float(x[i])+float(z));
        }
        if(!pre.empty()){
            float b=rms(x,1e-5f);
            for(int i=0;i<6656;i++)x[i]=B(float(x[i])*b*float(B(1.f+float(pre[i]))));
        }
    }
    return hidden;
}
inline void report(const string& name, const vector<B>& cpu,const vector<B>& dense){
    require(cpu.size()==dense.size(),"proof shape");
    int diff=0;
    for(size_t i=0;i<cpu.size();i++)diff+=!!memcmp(&cpu[i],&dense[i],sizeof(B));
    cout<<"PROOF "<<name<<" CPU to dense change="<<diff<<"/"<<cpu.size()<<"\n";
}
}

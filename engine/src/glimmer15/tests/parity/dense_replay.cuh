// Included only by test_block_b_linear. Independent of the packed path:
// no permutation/repack, gs256 scales, cp.async, epilogue, or split buffer.
// A lane reads four consecutive BF16 operands of each 16-column stripe.
// Match the Tensor Core dot order and combine split sums in increasing order.
__global__ void dense_replay(const bf *x,const bf *w,float *y,int split){
    int l=threadIdx.x,r=l/4,t=l%4;
    int tile=8*blockIdx.x;
    float result[4]={};
    for(int p=0;p<split;p++){
        float v[4]={};
        int start=((H/256)*p/split)*256,end=((H/256)*(p+1)/split)*256;
        // SM86 Wave 3 restarts the HMMA accumulator at K128.
        for(int col=start;col<end;col+=128){
          float partial[4]={};
          for(int k=col;k<col+128;k+=16){
            int base=r*H+k+t*4;
            const uint2 a=*reinterpret_cast<const uint2*>(x+base);
            const uint2 b=*reinterpret_cast<const uint2*>(x+base+8*H);
            const uint2 c=*reinterpret_cast<const uint2*>(w+base+tile*H);
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                         "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                         :"+f"(partial[0]),"+f"(partial[1]),"+f"(partial[2]),"+f"(partial[3])
                         :"r"(a.x),"r"(b.x),"r"(a.y),"r"(b.y),"r"(c.x),"r"(c.y));
          }
          for(int z=0;z<4;z++)v[z]=__fadd_rn(v[z],partial[z]);
        }
        for(int z=0;z<4;z++)result[z]=__fadd_rn(result[z],v[z]);
    }
    for(int z=0;z<4;z++)y[(r+8*(z/2))*I+tile+2*t+z%2]=result[z];
}

unsigned bits(bf x){
    unsigned short u;memcpy(&u,&x,sizeof(u));return u;
}

// Replay the *same* nonlinear operations on each pair of rounded gate/up
// values. A successful replay attributes every changed BF16 output bit to
// the difference in linear accumulator order. No tolerance for this check.
int replay_qad(const Job& fused,const vector<bf>& actual,const bf* ref,int layer){
    Data cpu("proof"+to_string(layer),getenv("GLIMMER_PROOF_DIR"));
    const auto x=cpu.get<bf>("x",16*H);
    vector<bf> input(16*H);
    CUDA(cudaMemcpy(input.data(),fused.x,input.size()*sizeof(bf),cudaMemcpyDeviceToHost));
    exact("CPU vs GPU QDQ operands",input,x);
    constexpr int N=16*I;
    const bf* host[2];
    vector<float> cuda[2];
    for(int i=0;i<2;i++){
        string tag=i?"up":"gate";
        host[i]=cpu.get<bf>(tag,N);
        Gpu<bf> w(I*H,cpu.get<bf>(tag+"_w",I*H));
        Gpu<float> dense(N),packed(N);
        dense_replay<<<I/8,32>>>(fused.x,w.p,dense.p,fused.split);
        CUDA(cudaGetLastError());
        Job j;j.w[0]=fused.w[i];j.x=fused.x;j.out=packed.p;j.split=fused.split;
        invoke(j);
        cuda[i]=dense.read();
        exact("dense MMA vs packed FP32 "+tag,packed.read(),cuda[i].data());
    }
    int diff=0,outside=0;
    for(int i=0;i<N;i++){
        auto silu=[](bf gate,bf up){
            float g=float(gate);
            return bf(float(bf(g/(1.f+expf(-g))))*float(up));
        };
        auto g=bf(cuda[0][i]),u=bf(cuda[1][i]);
        require(bits(silu(host[0][i],host[1][i]))==bits(ref[i]),"CPU SwiGLU bit replay");
        require(bits(silu(g,u))==bits(actual[i]),"CUDA SwiGLU bit replay");
        if(bits(actual[i])==bits(ref[i]))continue;
        ++diff;
        require(bits(g)!=bits(host[0][i])||bits(u)!=bits(host[1][i]),"unexpected nonlinear mismatch");
        if(fabsf(float(actual[i])-float(ref[i]))>0.002f+0.008f*fabsf(float(ref[i]))){
            ++outside;
            cout<<"PROOF layer="<<layer<<" split="<<fused.split<<" row="<<i/I<<" col="<<i%I
                <<hex<<" cpu_gate_up_y="<<bits(host[0][i])<<","<<bits(host[1][i])<<","<<bits(ref[i])
                <<" mma_gate_up_y="<<bits(g)<<","<<bits(u)<<","<<bits(actual[i])<<dec<<"\n";
        }
    }
    cout<<"PROOF FP32 dense vs packed 0/"<<2*N<<" activation replay 0/"<<2*N
        <<" changed="<<diff<<" outside="<<outside<<"\n";
    return outside;
}

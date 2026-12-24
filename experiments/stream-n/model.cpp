// Restricted stochastic game. Bits 0..3 encode the top left in the chosen orientation.
#include <cstdint>
#include <cstdlib>
#include <algorithm>
#include <cstdio>
using U = std::uint64_t;
static U row[2][65536], col[2][65536];
static constexpr U slots=1ULL<<28;
static U *keys;
static float *values;
static U count;

extern "C" void start(){
    keys=(U*)std::calloc(slots,sizeof(U));
    values=(float*)std::calloc(slots,sizeof(float));
    if (!keys || !values) std::abort();
    for(int r=0;r<65536;r++) for(int d=0;d<2;d++){
        int arr[4]={}, n=0;
        bool merged=false;
        for(int i=0;i<4;i++){
            int a=(r>>(4*(d?3-i:i)))&15;
            if(!a)continue;
            if(n && arr[n-1]==a && !merged){arr[n-1]++;merged=true;}
            else {arr[n++]=a;merged=false;}
        }
        for(int i=0;i<n;i++){
            int p=d?3-i:i;
            row[d][r]|=U(arr[i])<<(4*p);
            col[d][r]|=U(arr[i])<<(16*p);
        }
    }
}
inline unsigned pack(U b){
    return (b&15)|((b>>12)&240)|((b>>24)&3840)|((b>>36)&61440);
}
inline U moveb(U b,int a){
    int d=a&1;
    if(a<2) return row[d][b&65535]|(row[d][(b>>16)&65535]<<16)|
        (row[d][(b>>32)&65535]<<32)|(row[d][b>>48]<<48);
    return col[d][pack(b)]|(col[d][pack(b>>4)]<<4)|
        (col[d][pack(b>>8)]<<8)|(col[d][pack(b>>12)]<<12);
}
inline U empties(U b){return ~(b|(b>>1)|(b>>2)|(b>>3))&0x1111111111111111ULL;}
inline int cell(U b,int p){return (b>>(4*p))&15;}
inline U findslot(U b){
    U i=((b^(b>>31))*0x9e3779b97f4a7c15ULL)>>36;
    while(keys[i] && keys[i]!=b)i=(i+1)&(slots-1);
    return i;
}
// Up to one top-row large tile may drop by one row in its column.
// Check these constraints on the afterstate, before spawning.
inline bool allowed(U b){
    int drops=0;
    for(int i=0;i<4;i++)if(cell(b,i)!=14-i){
        if(cell(b,i+4)!=14-i || ++drops>1)return false;
    }
    if(cell(b,6)!=9&&cell(b,10)!=9&&cell(b,6)!=10)return false;
    return cell(b,7)==10||cell(b,11)==10||cell(b,7)==11;
}
double state(U b,int mass);
double value(U b,int mass){
    if(mass>=32780)return 1;
    if(mass<32768&&!allowed(b))return 0;
    U slot=findslot(b);
    if(keys[slot])return values[slot];
    if(++count>slots*0.85){std::fprintf(stderr,"Memo table full\n");std::abort();}
    U z=empties(b);
    int n=__builtin_popcountll(z);
    double s=0;
    while(z){
        U l=z&-z;
        z^=l;
        s+=.9*state(b|l,mass+2)+.1*state(b|(l<<1),mass+4);
    }
    if(n)s/=n;
    // Recursive insertions can have occupied the original slot.
    slot=findslot(b);
    keys[slot]=b;
    values[slot]=float(s);
    return s;
}
double state(U b,int mass){
    double best=0;
    for(int a=0;a<4;a++){
        U x=moveb(b,a);
        if(x!=b)best=std::max(best,value(x,mass));
        if(best>=1)return 1;
    }
    return best;
}
extern "C" U act(U b,int m,int *direction,double *best){
    U next=0; *direction=-1; *best=-1;
    for(int a=0;a<4;a++){
        U x=moveb(b,a);
        if(x==b)continue;
        double v=value(x,m);
        if(v>*best){*best=v;*direction=a;next=x;}
        if(v>=1)break;
    }
    return next;
}

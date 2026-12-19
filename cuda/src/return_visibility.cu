// Integrate transmittance before and termination probability around measured returns.
#include <cuda_runtime.h>
#include <cstdint>
__global__ void integrate(int n,const int64_t* offsets,const int* ids,const float* entry,
 const float* exit,const double* origin,const double* dir,const float* range,
 const float* band,const float* lower,const float* size,const int64_t* keys,
 const float* rho,float scale,float2* output) {
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i>=n) return;
 float a=range[i]-band[i],b=range[i]+band[i],tau[2]={0,0};
 for(int64_t j=offsets[i];j<offsets[i+1] && entry[j]<b && tau[0]<16;++j){
   int k=ids[j];
   for(int side=0;side<2;++side){
     float l=fmaxf(entry[j],side?a:.02f),r=fminf(exit[j],side?b:a);
     if(r<=l) continue;
     #pragma unroll
     for(int sample=0;sample<3;sample++){
       float t=l+(sample+.5f)*(r-l)/3.f;
       float x[3];
       #pragma unroll
       for(int d=0;d<3;d++)
          x[d]=__saturatef((origin[3*i+d]+dir[3*i+d]*t-lower[3*k+d])/size[k]);
       float raw=0;
       #pragma unroll
       for(int c=0;c<8;c++)
          raw+=((c&4)?x[0]:1-x[0])*((c&2)?x[1]:1-x[1])*((c&1)?x[2]:1-x[2])*rho[keys[k*8+c]];
       tau[side]+=(raw>1.1f?raw:expf(.909090909091f*raw-.904689820196f))*scale*(r-l)/3.f;
     }
   }
 }
 float v=expf(-tau[0]);
 output[i]=make_float2(v,v*(-expm1f(-tau[1])));
}
extern "C" int visibility(int n,const int64_t* offsets,const int* ids,const float* entry,
 const float* exit,const double* origin,const double* dir,const float* range,
 const float* band,const float* lower,const float* size,const int64_t* keys,
 const float* rho,float scale,float2* output,cudaStream_t stream){
 integrate<<<(n+127)/128,128,0,stream>>>(n,offsets,ids,entry,exit,origin,dir,range,band,lower,size,keys,rho,scale,output);
 return cudaGetLastError();
}

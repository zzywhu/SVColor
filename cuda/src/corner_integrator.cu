// Continuous corner SH0 radiance and density along ordered SVRaster leaf intervals.
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include "corner_trace.cuh"
#include "corner_tile_trace.cuh"

__device__ void sample_field(
    int leaf, float t, int ray, const float* origin, const float* direction,
    const float* lower, const float* size, const int64_t* keys,
    const float* density, const float* color, const float* high, const float* basis, int degree,
    float* weights, float& raw, float* rgb) {
    float xyz[3];
    for (int a=0;a<3;++a)
        xyz[a]=fminf(1.f,fmaxf(0.f,(origin[3*ray+a]+t*direction[3*ray+a]-lower[3*leaf+a])/size[leaf]));
    raw=0.f;
    for(int c=0;c<3;++c) rgb[c]=.5f;
    for(int k=0;k<8;++k) {
        float w=((k&4)?xyz[0]:1-xyz[0])*((k&2)?xyz[1]:1-xyz[1])*((k&1)?xyz[2]:1-xyz[2]);
        weights[k]=w;
        int64_t key=keys[8*leaf+k];
        raw+=w*density[key];
        for(int c=0;c<3;++c) rgb[c]+=.28209479177387814f*w*color[3*key+c];
    }
    for(int k=0;k<degree;++k)
        for(int c=0;c<3;++c) rgb[c]+=basis[15*ray+k]*high[(15*leaf+k)*3+c];
}
__global__ void integrate(
    int rays, const int64_t* offsets, const int* leaves, const float* entry, const float* exit,
    const float* origin, const float* direction, const float* lower, const float* size,
    const int64_t* keys, const float* density, const float* color, const float* high,
    const float* basis, const float* background, int degree, int samples, float scale,
    float* output, const float* grad, float* gd, float* gc, float* gh, float* gb,
    float* segment_stats) {
    int ray=blockIdx.x*blockDim.x+threadIdx.x;
    if(ray>=rays) return;
    float T=1.f, acc[5]={0,0,0,0,0}, median=0.f, prefix[5]={0,0,0,0,0};
    bool backward=grad!=nullptr;
    if (backward) {
        bool active = false;
        for (int c = 0; c < 6; ++c) active |= grad[7*ray+c] != 0.f;
        if (!active) {
            for (int c = 0; c < 3; ++c) gb[3*ray+c] = 0.f;
            return;
        }
    }
    for(int64_t seg=offsets[ray];seg<offsets[ray+1];++seg) {
        int leaf=leaves[seg];
        float begin=fmaxf(.05f,entry[seg]), end=exit[seg];
        float ds=fmaxf(0.f,end-begin)/samples;
        float mass=0.f, range_moment=0.f;
        for(int j=0;j<samples;++j) {
            float t=begin+(j+.5f)*ds, weights[8], raw, rgb[3];
            sample_field(leaf,t,ray,origin,direction,lower,size,keys,density,color,high,basis,degree,weights,raw,rgb);
            float sigma=raw>1.1f?raw:expf(.909090909091f*raw-.904689820196f);
            float transmission=expf(-scale*ds*sigma);
            float alpha=-expm1f(-scale*ds*sigma), w=T*alpha, after=T*transmission;
            float feature[5]={fmaxf(0.f,rgb[0]),fmaxf(0.f,rgb[1]),fmaxf(0.f,rgb[2]),t,t*t};
            if(backward) {
                float dtau=grad[7*ray+5]*(1.f-output[7*ray+5]);
                for(int c=0;c<5;++c) {
                    prefix[c]+=w*feature[c];
                    float remaining=output[7*ray+c]-prefix[c];
                    dtau+=grad[7*ray+c]*(after*feature[c]-remaining);
                }
                float dr=dtau*scale*ds*(raw>1.1f?1.f:.909090909091f*sigma);
                for(int k=0;k<8;++k) {
                    int64_t key=keys[8*leaf+k];
                    atomicAdd(gd+key,dr*weights[k]);
                    for(int c=0;c<3;++c)
                        if(rgb[c]>0) atomicAdd(gc+3*key+c,grad[7*ray+c]*w*.28209479177387814f*weights[k]);
                }
                for(int k=0;k<degree;++k)
                    for(int c=0;c<3;++c)
                        if(rgb[c]>0) atomicAdd(gh+(15*leaf+k)*3+c,grad[7*ray+c]*w*basis[15*ray+k]);
            } else {
                for(int c=0;c<5;++c) acc[c]+=w*feature[c];
                if(T>.5f && after<=.5f) median=begin+j*ds+logf(T/.5f)/(scale*sigma);
                if(segment_stats!=nullptr) {
                    mass+=w;
                    range_moment+=w*t;
                }
            }
            T=after;
        }
        if(segment_stats!=nullptr) {
            segment_stats[2*seg]=mass;
            segment_stats[2*seg+1]=mass>0.f?range_moment/mass:0.f;
        }
    }
    if(backward) {
        for(int c=0;c<3;++c) gb[3*ray+c]=grad[7*ray+c]*T;
    } else {
        for(int c=0;c<5;++c) output[7*ray+c]=acc[c]+(c<3?T*background[3*ray+c]:0.f);
        output[7*ray+5]=1.f-T;
        output[7*ray+6]=median;
    }
}
extern "C" int render_corner_rays(
    int n, const int64_t* offsets, const int* leaves, const float* entry, const float* exit,
    const float* origin, const float* direction, const float* lower, const float* size,
    const int64_t* keys, const float* density, const float* color, const float* high,
    const float* basis, const float* background, int degree, int samples, float scale,
    float* out, const float* grad, float* gd, float* gc, float* gh, float* gb,
    float* segment_stats, cudaStream_t stream) {
    integrate<<<(n+127)/128,128,0,stream>>>(n,offsets,leaves,entry,exit,origin,direction,lower,size,
        keys,density,color,high,basis,background,degree,samples,scale,out,grad,gd,gc,gh,gb,segment_stats);
    return cudaGetLastError();
}

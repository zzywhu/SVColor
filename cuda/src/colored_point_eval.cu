// Depth-test all colored samples, with source-frame exclusions applied before occlusion.
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

__global__ void project_points(const float3 *xyz, const int *source, int n,
                               const double *p, int width, int height,
                               int first, int last, unsigned long long *out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || (source[i] >= first && source[i] < last)) return;
    float3 q = xyz[i];
    double z = p[8]*q.x+p[9]*q.y+p[10]*q.z+p[11];
    if (z <= 1e-6) return;
    double u = p[12]*(p[0]*q.x+p[1]*q.y+p[2]*q.z+p[3])/z+p[14];
    double v = p[13]*(p[4]*q.x+p[5]*q.y+p[6]*q.z+p[7])/z+p[15];
    if (!(u > -.5 && v > -.5 && u < width-.5 && v < height-.5)) return;
    int pixel = int(floor(v+.5))*width + int(floor(u+.5));
    auto key = (static_cast<unsigned long long>(__float_as_uint(float(z))) << 32) | unsigned(i);
    atomicMin(out+pixel,key);

}

extern "C" int project_colored(const float3 *xyz, const int *source, int n, const double *p,
                               int width, int height, int first, int last,
                               unsigned long long *out, cudaStream_t stream) {
    project_points<<<(n+255)/256,256,0,stream>>>(xyz,source,n,p,width,height,first,last,out);
    return cudaGetLastError();
}

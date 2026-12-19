// Depth-test all colored samples, with source-frame exclusions applied before occlusion.
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

__global__ void project_points(const float3 *xyz, const int *source, int n,
                               const double *p, int width, int height,
                               int first, int last, unsigned long long *out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || (source && source[i] >= first && source[i] < last)) return;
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

// A source pixel wins at most one return. Each return projects to one pixel,
// so within this launch no two threads update the same return. Launches are
// ordered by camera index on one stream, preserving the earlier view on ties.
__global__ void select_return_rgb(const float3 *xyz, const double *p,
                                  const unsigned long long *buffer, int pixels,
                                  int frame, double *best, int *source, int *sample) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= pixels) return;
    int i = int(buffer[j]);
    if (i < 0) return;
    float3 q = xyz[i];
    double z = p[8]*q.x+p[9]*q.y+p[10]*q.z+p[11];
    if (!(z > .5 && z < 80.)) return;
    double x = p[0]*q.x+p[1]*q.y+p[2]*q.z+p[3];
    double y = p[4]*q.x+p[5]*q.y+p[6]*q.z+p[7];
    double r2 = x*x+y*y+z*z;
    if (r2 > 900. || r2 >= best[i]) return;
    best[i] = r2;
    source[i] = frame;
    sample[i] = j;
}

// ranges is a host array of (camera, start, end) for training views only.
// The final target projection has no distance cutoff. Only its winning samples
// need RGB, so images can stay on the host during BA.
extern "C" int reproject_ba(const float3 *xyz, int count, const double *poses,
                            const int *ranges, int cameras, int target, int w, int h,
                            unsigned long long *buffer, double *best, int *source,
                            int *sample, cudaStream_t stream) {
    for (int k=0; k<cameras; ++k) {
        int frame=ranges[3*k], start=ranges[3*k+1], end=ranges[3*k+2];
        if (start>=end) continue;
        const double *p=poses+16*frame;
        cudaError_t err=cudaMemsetAsync(buffer, 0xff, w*h*sizeof(*buffer), stream);
        if (err!=cudaSuccess) return err;
        project_points<<<(end-start+255)/256,256,0,stream>>>(
            xyz+start,nullptr,end-start,p,w,h,0,0,buffer);
        select_return_rgb<<<(w*h+255)/256,256,0,stream>>>(
            xyz+start,p,buffer,w*h,frame,best+start,source+start,sample+start);
    }
    cudaError_t err=cudaMemsetAsync(buffer, 0xff, w*h*sizeof(*buffer), stream);
    if (err!=cudaSuccess) return err;
    return project_colored(xyz,source,count,poses+16*target,w,h,-1,0,buffer,stream);
}

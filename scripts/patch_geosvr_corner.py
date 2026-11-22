"""Prepare isolated GeoSVR with trilinearly interpolated shared corner SH colors.

Only triinterp1 is enabled: its single midpoint density/color quadrature is
identical between the CUDA tile renderer and the differentiable BA ray path.
"""
import hashlib
from pathlib import Path
import subprocess

from scripts.patch_geosvr import ROOT, UPSTREAM, hooks

DESTINATION = ROOT/'third_party/GeoSVR_Corner'


def write_changed(path,source):
    if not path.exists() or path.read_text()!=source:
        path.write_text(source)


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f'Expected one source anchor: {old[:100]!r}')
    return source.replace(old,new)


def patch_forward(source):
    source = source.replace('const float3* __restrict__ rgbs,','const float3* __restrict__ rgbs,\n    const int color_stride,')
    source = source.replace('const float3* rgbs,','const float3* rgbs,\n    const int color_stride,')
    source = source.replace('const float* rgbs,','const float* rgbs,\n    const int color_stride,')
    source = source.replace('        rgbs,\n','        rgbs,\n        color_stride,\n')
    source = source.replace('        (float3*)rgbs,\n','        (float3*)rgbs,\n        color_stride,\n')
    source = source.replace('            rgbs.contiguous().data_ptr<float>(),\n','            rgbs.contiguous().data_ptr<float>(),\n            rgbs.size(1),\n')
    source = replace_once(source,'rgbs.size(1) != 3','(rgbs.size(1) != 3 && rgbs.size(1) != 24)')
    source = source.replace('__shared__ float3 collected_rgb[BLOCK_SIZE];','__shared__ float3 collected_rgb[BLOCK_SIZE * 8];')
    source = source.replace('            collected_rgb[thread_id] = rgbs[vox_id];',
        '            for (int k=0; k<color_stride/3; ++k)\n                collected_rgb[thread_id*8+k] = rgbs[vox_id*(color_stride/3)+k];')
    source = replace_once(source,'            C = C + pt_w * collected_rgb[j];', '''            float3 color = collected_rgb[j*8];
            if (color_stride == 24) {
                const float3 color_q = (1.f/vox_l) * (ro + (0.5f * (a+b)) * rd - (vox_c - 0.5f*vox_l));
                float color_weights[8];
                tri_interp_weight(color_q, color_weights);
                color = make_float3(0.f, 0.f, 0.f);
                for (int k=0; k<8; ++k)
                    color = color + color_weights[k] * collected_rgb[j*8+k];
            }
            C = C + pt_w * color;''')
    return source


def patch_backward(source):
    source = source.replace('const float3* __restrict__ rgbs,','const float3* __restrict__ rgbs,\n    const int color_stride,')
    source = source.replace('const float3* rgbs,','const float3* rgbs,\n    const int color_stride,')
    source = source.replace('        rgbs,\n','        rgbs,\n        color_stride,\n')
    source = source.replace('        (float3*)(rgbs.contiguous().data_ptr<float>()),\n',
        '        (float3*)(rgbs.contiguous().data_ptr<float>()),\n        rgbs.size(1),\n')
    source = source.replace('__shared__ float3 collected_rgb[BLOCK_SIZE];','__shared__ float3 collected_rgb[BLOCK_SIZE * 8];')
    source = source.replace('            collected_rgb[thread_id] = rgbs[vox_id];',
        '            for (int k=0; k<color_stride/3; ++k)\n                collected_rgb[thread_id*8+k] = rgbs[vox_id*(color_stride/3)+k];')
    source = replace_once(source,'            const float3 c = collected_rgb[j];', '''            float color_weights[8] = {1.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
            float3 c = collected_rgb[j*8];
            if (color_stride == 24) {
                const float3 color_q = (1.f/vox_l) * (ro + (0.5f * (a+b)) * rd - (vox_c - 0.5f*vox_l));
                tri_interp_weight(color_q, color_weights);
                c = make_float3(0.f,0.f,0.f);
                for (int k=0; k<8; ++k)
                    c = c + color_weights[k] * collected_rgb[j*8+k];
            }''')
    start = source.index('            float grad_pack[12];')
    stop = source.index('\n        }\n    }\n}',start)
    source = source[:start]+'''            const int stride = 8 + color_stride;
            float grad_pack[32];
            for (int k=0; k<8; ++k)
                grad_pack[k] = dL_dgeo_params[k];
            for (int k=0; k<color_stride/3; ++k)
                for (int channel=0; channel<3; ++channel)
                    grad_pack[8+3*k+channel] = color_weights[k]*dL_drgb[channel];
            // Offset adjacent pixel threads across channels, as upstream does for
            // voxel colors. Avoid serializing a whole warp on the same address.
            if (color_stride == 24) {
                #pragma unroll
                for (int k=0; k<32; ++k) {
                    const int channel = (thread_id+k)&31;
                    atomicAdd(dL_dvox + vox_id*32+channel,grad_pack[channel]);
                }
            } else {
                #pragma unroll
                for (int k=0; k<11; ++k) {
                    const int channel = (thread_id+k)%11;
                    atomicAdd(dL_dvox + vox_id*11+channel,grad_pack[channel]);
                }
            }
            atomicAdd(subdiv_grad + vox_id,fabs(dL_dalpha*alpha));'''+source[stop:]
    source = source.replace('float* dL_dvox)','float* dL_dvox, float* subdiv_grad)')
    source = replace_once(source,'        dL_dvox);','        dL_dvox,subdiv_grad);')
    source = replace_once(source,'        dL_dvox.contiguous().data_ptr<float>());',
        '        dL_dvox.contiguous().data_ptr<float>(),\n        subdiv_p_bw.contiguous().data_ptr<float>());')
    source = replace_once(source,'geos.size(1)+3+1','geos.size(1)+rgbs.size(1)')
    anchor = '    torch::Tensor dL_dvox = torch::zeros({P, geos.size(1)+rgbs.size(1)}, vox_centers.options());'
    source = replace_once(source,anchor,anchor+'\n    torch::Tensor subdiv_p_bw = torch::zeros({P,1},vox_centers.options());')
    source = replace_once(source,'split({geos.size(1), 3, 1}, 1)','split({geos.size(1), rgbs.size(1)}, 1)')
    source = replace_once(source,'    torch::Tensor subdiv_p_bw = gradient_lst[2];\n','')
    return source


def prepare():
    if not DESTINATION.exists():
        subprocess.run(['git','clone','--shared',str(UPSTREAM),str(DESTINATION)],check=True)
    source = hooks((UPSTREAM/'train.py').read_text())
    source = replace_once(source,'from src.sparse_voxel_model import SparseVoxelModel',
                           'from src.geosvr_corner import CornerSparseVoxelModel as SparseVoxelModel')
    write_changed(DESTINATION/'train.py',source)
    for filename,patch in (('forward.cu',patch_forward),('backward.cu',patch_backward)):
        write_changed(DESTINATION/'cuda/src'/filename,patch((UPSTREAM/'cuda/src'/filename).read_text()))
    io = (UPSTREAM/'src/sparse_voxel_gears/io.py').read_text()
    io = replace_once(io,"            'active_sh_degree': self.active_sh_degree,",
        "            'color_layout': getattr(self, 'color_layout', 'voxel'),\n            'active_sh_degree': self.active_sh_degree,")
    io = replace_once(io,"        self.active_sh_degree = state_dict['active_sh_degree']",
        "        self.loaded_color_layout = state_dict.get('color_layout', 'voxel')\n        self.active_sh_degree = state_dict['active_sh_degree']")
    write_changed(DESTINATION/'src/sparse_voxel_gears/io.py',io)
    provenance = dict(checkout=str(DESTINATION), upstream=str(UPSTREAM), color_layout='corner',
        native_training_hooks=True, supported_geo_mode='triinterp1',
        backward_accumulation='CUDA aligned 32-channel staggered atomics; separate subdivision gradient',
        backward_sha256=hashlib.sha256((DESTINATION/'cuda/src/backward.cu').read_bytes()).hexdigest(),
        upstream_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=UPSTREAM,text=True).strip(),
        train_sha256=hashlib.sha256(source.encode()).hexdigest())
    return provenance


if __name__ == '__main__':
    print(prepare())

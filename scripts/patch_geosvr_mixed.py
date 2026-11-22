"""Isolated GeoSVR variant: shared vertex SH0 and per-voxel higher SH."""
import hashlib
import subprocess

from scripts.patch_geosvr import ROOT,UPSTREAM,hooks
from scripts.patch_geosvr_corner import patch_forward,patch_backward,replace_once,write_changed

DESTINATION = ROOT/'third_party/GeoSVR_Mixed'


def mixed_forward(source):
    source = patch_forward(source)
    return replace_once(source,'            C = C + pt_w * color;',
        '''            color = make_float3(fmaxf(color.x,0.f),fmaxf(color.y,0.f),fmaxf(color.z,0.f));
            C = C + pt_w * color;''')


def mixed_backward(source):
    source = patch_backward(source)
    source = replace_once(source,'            // The gradients w.r.t. voxel alpha.',
        '''            const float3 color_before_clamp = c;
            c = make_float3(fmaxf(c.x,0.f),fmaxf(c.y,0.f),fmaxf(c.z,0.f));
            // The gradients w.r.t. voxel alpha.''')
    return replace_once(source,'            float grad_pack[32];',
        '''            if (color_before_clamp.x<=0.f) dL_drgb[0]=0.f;
            if (color_before_clamp.y<=0.f) dL_drgb[1]=0.f;
            if (color_before_clamp.z<=0.f) dL_drgb[2]=0.f;
            float grad_pack[32];''')


def prepare():
    if not DESTINATION.exists():
        subprocess.run(['git','clone','--shared',str(UPSTREAM),str(DESTINATION)],check=True)
    source = hooks((UPSTREAM/'train.py').read_text())
    source = replace_once(source,'from src.sparse_voxel_model import SparseVoxelModel',
        'from src.geosvr_mixed import MixedSparseVoxelModel as SparseVoxelModel')
    write_changed(DESTINATION/'train.py',source)
    for filename,patch in (('forward.cu',mixed_forward),('backward.cu',mixed_backward)):
        write_changed(DESTINATION/'cuda/src'/filename,patch((UPSTREAM/'cuda/src'/filename).read_text()))
    io = (UPSTREAM/'src/sparse_voxel_gears/io.py').read_text()
    io = replace_once(io,"            'active_sh_degree': self.active_sh_degree,",
        "            'color_layout': getattr(self,'color_layout','voxel'),\n            'active_sh_degree': self.active_sh_degree,")
    io = replace_once(io,"        self.active_sh_degree = state_dict['active_sh_degree']",
        "        self.loaded_color_layout = state_dict.get('color_layout','voxel')\n        self.active_sh_degree = state_dict['active_sh_degree']")
    write_changed(DESTINATION/'src/sparse_voxel_gears/io.py',io)
    return dict(checkout=str(DESTINATION),upstream=str(UPSTREAM),color_layout='corner_sh0',
        description='Corner SH0 interpolated at midpoint, per-voxel higher SH, clamp after sum',
        supported_geo_mode='triinterp1',native_training_hooks=True,
        backward_accumulation='Aligned 32-channel staggered atomics, separate subdivision gradient',
        upstream_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=UPSTREAM,text=True).strip(),
        backward_sha256=hashlib.sha256((DESTINATION/'cuda/src/backward.cu').read_bytes()).hexdigest(),
        train_sha256=hashlib.sha256(source.encode()).hexdigest())


if __name__ == '__main__':
    print(prepare())

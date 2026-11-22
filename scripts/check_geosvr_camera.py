"""Check the exported camera against real native CUDA rays and PGSR depth geometry."""
import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

import numpy as np
import torch

from scripts.prepare_geosvr import export
# Match the native worker's module precedence, including duplicate src modules.
sys.path[:0]=[str(ROOT/'third_party/GeoSVR'),str(ROOT/'third_party/GeoSVR/cuda')]
from src.cameras import Camera
from src.dataloader.reader_nerf_dataset import read_a_camera, parse_principle_point
from src.geosvr_camera import configure_geometry_camera, pose_intrinsics
from src.utils.depth_utils import get_points_from_depth


@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=Path('/media/zzy/T7/SLAM_DATASET/EasyColor-Dataset/r3lio/Campus_obj'))
    parser.add_argument('--calibration',type=Path,default=ROOT/'cfg/easycolor_r3lio_calibration.yaml')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    report=dict(protocol='No training. Read exported first native camera, execute CUDA compute_rd, project rays with original OpenCV K, compare native depth2pts with PGSR geometry.',modes={})
    with TemporaryDirectory(prefix='geosvr_camera_contract_') as temporary:
        for pixels in ('legacy','opencv'):
            directory=Path(temporary)/pixels
            export(args.source,args.calibration,args.source/'pose/pose_init.txt',directory,camera_pixels=pixels)
            document=json.loads((directory/'transforms.json').read_text())
            meta=json.loads((directory/'easycolor_manifest.json').read_text())
            info=read_a_camera(document['frames'][0],document['camera_angle_x'],document['camera_angle_y'],
                parse_principle_point(document,True),parse_principle_point(document,False),str(directory),'.png')
            # Identity extrinsics isolate the pixel contract, independent of pose precision.
            w,h=meta['image_size'];k=np.asarray(meta['intrinsics'])
            camera=Camera(info.image_name,np.eye(4),info.fovx,info.fovy,info.cx_p,info.cy_p,
                np.eye(3),np.zeros(3),image=torch.zeros(3,h,w))
            configure_geometry_camera(camera,meta)
            assert camera.get_k().dtype==torch.float32
            assert camera.get_inv_k().dtype==torch.float32
            # The native multi-view homography uses these float32 matmuls.
            homography=camera.get_k() @ torch.eye(3,device='cuda') @ camera.get_inv_k()
            torch.testing.assert_close(homography,torch.eye(3,device='cuda'),atol=1e-6,rtol=0)
            rays=camera.compute_rd().permute(1,2,0).cpu().numpy()
            yy,xx=np.mgrid[:h,:w];grid=np.stack((xx,yy),-1)
            projection=rays[...,:2]/rays[...,2:]*np.diag(k)[:2]+k[:2,2]
            error=projection-grid
            ba_k=pose_intrinsics(meta)
            ba_rays=np.concatenate(((grid-ba_k[:2,2])/np.diag(ba_k)[:2],np.ones((h,w,1))),-1)
            depth=torch.full((1,h,w),10.,device='cuda')
            native_points=camera.depth2pts(depth).permute(1,2,0).reshape(-1,3)
            pgsr_points=get_points_from_depth(camera,depth)
            values=dict(raw_intrinsics=k.tolist(),exported_cxcy=[document['cx'],document['cy']],
                mean_index_error_xy=error.mean((0,1)).tolist(),max_index_error_px=float(np.abs(error).max()),
                ba_vs_cuda_max_direction_component=float(np.abs(ba_rays-rays).max()),
                cuda_vs_pgsr_max_point_difference_m=float((native_points-pgsr_points).abs().max()))
            values['native_multiview_intrinsics_dtype']=str(homography.dtype)
            np.testing.assert_allclose(ba_rays,rays,atol=2e-7,rtol=0)
            np.testing.assert_allclose(error,.5 if pixels=='legacy' else 0.,atol=1e-4,rtol=0)
            if pixels=='opencv':
                assert values['cuda_vs_pgsr_max_point_difference_m']<2e-6
            report['modes'][pixels]=values
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()

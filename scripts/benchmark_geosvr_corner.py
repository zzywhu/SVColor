"""Same-checkpoint, native-resolution corner-SH CUDA profiling and regression probes."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.profiler import ProfilerActivity, profile, record_function

from src.config import cfg
from src.dataloader.data_pack import DataPack
from src.geosvr_corner import CornerSparseVoxelModel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--iteration',type=int,default=20)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--profile',action='store_true')
    args = parser.parse_args()
    args.run,args.output = args.run.resolve(),args.output.resolve()
    cfg.merge_from_file(str(args.run/'geosvr/config.yaml'))
    pack = DataPack(cfg.data,cfg.model.white_background)
    model = CornerSparseVoxelModel(cfg.model)
    model.load_iteration(args.iteration)
    cameras = list(pack.get_train_cameras())
    selected = [cameras[i] for i in (0,90,180,270)]
    model.optimizer_init(cfg.optimizer)
    # Optimizer runs its complete update kernels but cannot change the common input.
    for group in model.optimizer.param_groups:
        group['lr'] = 0.
    def step(camera, collect=False):
        target = camera.image.cuda()
        model.optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        before = perf_counter()
        with record_function('corner_forward'):
            package = model.render(camera,ss=1.5,output_depth=True,output_normal=True,output_T=True)
            loss = (package['color']-target).square().mean()+1e-3*package['normal'].square().mean()
        torch.cuda.synchronize()
        forward = perf_counter()-before
        with record_function('corner_backward'):
            loss.backward()
        torch.cuda.synchronize()
        backward = perf_counter()-before-forward
        if collect:
            probes = dict(rgb=package['color'].detach().cpu().numpy())
            for name in ('_geo_grid_pts','_sh0','_shs'):
                grad = getattr(model,name).grad.detach().flatten()
                ids = torch.linspace(0,len(grad)-1,min(len(grad),100000),device='cuda').long().clamp_(0,len(grad)-1)
                probes[name] = grad[ids].cpu().numpy()
            np.savez_compressed(args.output.with_suffix('.npz'),**probes)
        start_optimizer = perf_counter()
        with record_function('corner_optimizer'):
            model.optimizer.step()
        torch.cuda.synchronize()
        return dict(forward_ms=1000*forward,backward_ms=1000*backward,
            optimizer_ms=1000*(perf_counter()-start_optimizer),loss=float(loss.detach()))
    for camera in selected:
        step(camera)
    measurements = [step(camera,collect=i==0) for i,camera in enumerate(selected*3)]
    report = dict(checkpoint=str(model.loaded_path),voxels=model.num_voxels,corners=model.num_grid_pts,
        active_sh_degree=model.active_sh_degree,measurements=measurements,
        median_ms={name:float(np.median([x[name] for x in measurements])) for name in
                   ('forward_ms','backward_ms','optimizer_ms')},
        peak_memory_gb=torch.cuda.max_memory_allocated()/2**30)
    if args.profile:
        with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA]) as prof:
            for camera in selected:
                step(camera)
        args.output.with_suffix('.profile.txt').write_text(prof.key_averages().table(sort_by='self_cuda_time_total',row_limit=30))
        prof.export_chrome_trace(str(args.output.with_suffix('.trace.json')))
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='measurements'},indent=2),flush=True)


if __name__ == '__main__':
    main()

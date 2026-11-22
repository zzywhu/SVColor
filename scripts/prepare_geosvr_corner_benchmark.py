"""Convert a valid voxel-SH field to a corner-SH field for fine-grid timing only."""
import argparse
from pathlib import Path

import torch

from src.config import cfg
from src.sparse_voxel_model import SparseVoxelModel


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    out = args.output.resolve()/'geosvr'
    out.mkdir(parents=True,exist_ok=False)
    cfg.merge_from_file(str(args.source.resolve()/'geosvr/config.yaml'))
    model = SparseVoxelModel(cfg.model)
    model.load_iteration(20000)
    counts = model.vox_key.flatten().bincount(minlength=model.num_grid_pts).clamp_min(1)[:,None]
    for name in ('_sh0','_shs'):
        values = getattr(model,name).detach()
        flat = values.flatten(1)
        result = flat.new_empty((model.num_grid_pts,flat.shape[1]))
        for channel in range(0,flat.shape[1],3):
            summed = flat.new_zeros((model.num_grid_pts,3))
            for begin in range(0,model.num_voxels,32768):
                end = min(begin+32768,model.num_voxels)
                batch = flat[begin:end,channel:channel+3,None].transpose(1,2).expand(-1,8,-1)
                summed.index_add_(0,model.vox_key[begin:end].flatten(),batch.reshape(-1,3))
            result[:,channel:channel+3] = summed/counts
        setattr(model,name,result.reshape(model.num_grid_pts,*values.shape[1:]))
    model.color_layout = 'corner'
    model.model_path = str(out)
    cfg.model.model_path = str(out)
    (out/'config.yaml').write_text(cfg.dump())
    model.save_iteration(20000)
    print(dict(voxels=model.num_voxels,corners=model.num_grid_pts,output=str(out)),flush=True)


if __name__ == '__main__':
    main()

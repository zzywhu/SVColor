"""Optional LiDAR-only regularizers; appearance and poses stay fixed."""
import torch


def ray_distortion(package,measured):
    """Mip-NeRF360/DVGO concentration equation on actual metric LiDAR rays.

    Unit is metres. Only well-observed first returns close to the measured
    surface enter the reduction; the independent measured-return losses remain.
    """
    d=package['distribution'];w=d['weight'];t=d['distance'];rows=d['rows'];offsets=d['offsets']
    pw=torch.cat((w.new_zeros(1).double(),w.double().cumsum(0)))
    pwt=torch.cat((w.new_zeros(1).double(),(w*t).double().cumsum(0)))
    before_w=pw[:-1]-pw[offsets[:-1]][rows]
    before_wt=pwt[:-1]-pwt[offsets[:-1]][rows]
    per_sample=w.square()*d['interval']/3+2*w*(t*before_w-before_wt)
    values=w.new_zeros(len(measured)).double().index_add(0,rows,per_sample)
    mask=(package['intersected']&(package['mass']>.8)&((package['depth']-measured).abs()<.25)).detach()
    return (values[mask].mean().to(w.dtype) if mask.any() else w.sum()*0),int(mask.sum())


def density_tv(density,keys):
    """Undirected L1 differences along12 voxel edges, using shared corner keys.

    Same grid-edge objective as SVRaster/GeoSVR TV. Equal corners use zero
    subgradient; no extra smoothing across unconnected cells or scene gaps.
    Return sum for the upstream coefficient convention, and mean for logging.
    """
    corners=density.flatten()[keys.long()]
    values=[]
    for axis in (1,2,4):
        source=[i for i in range(8) if not i&axis]
        values.append((corners[:,source]-corners[:,[i^axis for i in source]]).abs())
    differences=torch.cat(values,dim=1)
    return differences.sum(),differences.detach().mean()

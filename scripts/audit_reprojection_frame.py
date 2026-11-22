"""Reproduce one EasyColor score and diagnose regional, tone and alignment errors."""
import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

import cv2
import numpy as np
from src.colored_cloud import build_clouds,CloudRenderer,read_image,masked_psnr,REPROJECTION_EXCLUSION_SECONDS
from src.dataloader.pose_inputs import camera_table


def score(gt,pred,mask):
    if not mask.any():return None
    return float(-10*np.log10(max(float(((gt.astype(float)-pred.astype(float))[mask]**2).mean()),1e-10)/255**2))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference-run',type=Path,required=True)
    parser.add_argument('--candidate-run',type=Path,required=True)
    parser.add_argument('--frame',type=int,default=0)
    parser.add_argument('--reference-pose',type=Path,help='Override query/training pose table, e.g. a matched localization snapshot')
    parser.add_argument('--candidate-pose',type=Path)
    parser.add_argument('--output-dir',type=Path)
    parser.add_argument('--skip-shift',action='store_true',help='Skip the optional image-translation diagnostic')
    args=parser.parse_args()
    reference,candidate=args.reference_run.resolve(),args.candidate_run.resolve()
    out=args.output_dir or candidate/'reprojection_audit'/f'{args.frame:06d}';out.mkdir(parents=True,exist_ok=True)
    meta=json.loads((candidate/'input_manifest.json').read_text())
    record=json.loads((candidate/'run.json').read_text())
    poses=dict(initial=camera_table(reference/'pose_init.txt',meta['frames']),
        reference=camera_table(args.reference_pose or reference/'pose_final.txt',meta['frames']),
        candidate=camera_table(args.candidate_pose or candidate/'pose_final.txt',meta['frames']))
    times=np.asarray([frame['timestamp'] for frame in meta['frames']]);frame=args.frame
    first=times.searchsorted(times[frame]-REPROJECTION_EXCLUSION_SECONDS,side='left')
    last=times.searchsorted(times[frame]+REPROJECTION_EXCLUSION_SECONDS,side='right')
    k=np.asarray(meta['intrinsics']);intrinsics=[k[0,0],k[1,1],k[0,2],k[1,2]]
    w,h=meta['image_size'];gt=read_image(meta,frame)
    cv2.imwrite(str(out/'gt.png'),gt)
    with TemporaryDirectory(prefix='svcolor_score_audit_') as directory:
        directory=Path(directory)
        build_clouds(directory,meta,poses,record['train_frames'])
        renderer=CloudRenderer(directory,list(poses),w,h)
        images,masks={},{}
        for name,table in poses.items():
            images[name],masks[name]=renderer.render(name,np.r_[table[frame,:3].ravel(),intrinsics],first,last)
        common=np.logical_and.reduce(list(masks.values()))
        np.testing.assert_equal(int(common.sum())>100,True)
        cv2.imwrite(str(out/'common_mask.png'),common.astype(np.uint8)*255)
        masked_gt=gt.copy();masked_gt[~common]=0;cv2.imwrite(str(out/'gt_common.png'),masked_gt)
        y,x=np.mgrid[:h,:w]
        regions={'upper_y0_299':y<300,'middle_y300_499':(y>=300)&(y<500),'lower_y500_end':y>=500,
                 'center_box':(x>=300)&(x<550)&(y>=175)&(y<600)}
        report=dict(frame=frame,common_pixels=int(common.sum()),methods={},
            reference_pose=str((args.reference_pose or reference/'pose_final.txt').resolve()),
            candidate_pose=str((args.candidate_pose or candidate/'pose_final.txt').resolve()),
            diagnostics_only='Tone fitting, blurring and shifts below are diagnostics, not replacements for the formal unmodified PSNR.')
        safe=cv2.erode(common.astype(np.uint8),np.ones((17,17),np.uint8),
            borderType=cv2.BORDER_CONSTANT,borderValue=0).astype(bool)
        for name,pred in images.items():
            native=float(masked_psnr(gt,pred,common,int(common.sum())))
            numpy_score=score(gt,pred,common)
            np.testing.assert_allclose(native,numpy_score,atol=1e-9)
            error=((gt.astype(float)-pred.astype(float))**2).mean(2)
            total=float(error[common].sum())
            row=dict(psnr_db=native,numpy_psnr_db=numpy_score,
                mean_signed_bgr=(pred.astype(float)-gt)[common].mean(0).tolist(),regions={})
            for label,region in regions.items():
                mask=common&region
                row['regions'][label]=dict(pixels=int(mask.sum()),psnr_db=score(gt,pred,mask),
                    fraction_total_squared_error=float(error[mask].sum()/total),
                    mean_signed_bgr=(pred.astype(float)-gt)[mask].mean(0).tolist() if mask.any() else None)
            p,g=pred[common].astype(float),gt[common].astype(float)
            gain=((p-p.mean(0))*(g-g.mean(0))).sum(0)/((p-p.mean(0))**2).sum(0).clip(1e-10)
            bias=g.mean(0)-gain*p.mean(0)
            adjusted=(pred.astype(float)*gain+bias).clip(0,255)
            row['tone_fit_diagnostic']=dict(gain_bgr=gain.tolist(),bias_bgr=bias.tolist(),psnr_db=score(gt,adjusted,common))
            row['blur_diagnostic']={}
            for sigma in (.75,1.5,3.):
                weight=cv2.GaussianBlur(masks[name].astype(float),(0,0),sigma)
                smooth=cv2.GaussianBlur(pred.astype(float)*masks[name][...,None],(0,0),sigma)/weight[...,None].clip(1e-8)
                row['blur_diagnostic'][str(sigma)]=score(gt,smooth,common)
            if safe.sum()>100 and not args.skip_shift:
                best=(score(gt,pred,safe),0,0)
                for dy in range(-8,9):
                    for dx in range(-8,9):
                        value=score(gt,np.roll(pred,(dy,dx),(0,1)),safe)
                        if value>best[0]:best=(value,dx,dy)
                row['translation_diagnostic']=dict(safe_pixels=int(safe.sum()),unshifted_psnr_db=score(gt,pred,safe),
                    best_psnr_db=best[0],shift_dx=best[1],shift_dy=best[2])
            report['methods'][name]=row
            cv2.imwrite(str(out/f'{name}.png'),pred)
            heat=cv2.applyColorMap(np.clip(np.sqrt(error)*255/80,0,255).astype(np.uint8),cv2.COLORMAP_TURBO)
            heat[~common]=0;cv2.imwrite(str(out/f'{name}_error.png'),heat)
        cross_images,cross_masks={},{}
        for color in ('reference','candidate'):
            for query in ('reference','candidate'):
                key=f'{color}_colors_{query}_query'
                cross_images[key],cross_masks[key]=renderer.render(color,
                    np.r_[poses[query][frame,:3].ravel(),intrinsics],first,last)
                cv2.imwrite(str(out/f'{key}.png'),cross_images[key])
        cross_common=np.logical_and.reduce(list(cross_masks.values()))
        report['cross_query_diagnostic']=dict(common_pixels=int(cross_common.sum()),
            psnr_db={key:score(gt,pred,cross_common) for key,pred in cross_images.items()},
            definition='Same four-way mask; independently trained-photo-colored clouds crossed with the two final query poses. Diagnostic only.')
        (out/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()

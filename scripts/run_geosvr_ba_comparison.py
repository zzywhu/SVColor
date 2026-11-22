"""Run matched full GeoSVR controls from raw EasyColor poses, sequentially on one GPU."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
from zoneinfo import ZoneInfo

import numpy as np
import cv2

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--steps', type=int, default=20000)
    args = parser.parse_args()
    parent = ROOT/'output/EasyColor/Campus_obj'
    stamp = datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S')
    report_path = parent/f'geosvr_ba_comparison_{stamp}.json'
    report = dict(status='running', steps=args.steps, comparison='Same LiDAR weight .002, native GeoSVR, raw pose_init; camera BA off versus on', arms={})
    def save():
        temporary = report_path.with_suffix('.tmp')
        temporary.write_text(json.dumps(report,indent=2)+'\n')
        temporary.replace(report_path)
    save()
    print('Comparison:',report_path,flush=True)
    try:
        for name in ('fixed_pose','joint_ba'):
            # Outputs retain dataset/sequence/timestamp without an extra experiment hierarchy.
            out = parent/datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S')
            command = [sys.executable,'-u',str(ROOT/'run_geosvr_ba.py'),'--steps',str(args.steps),'--output-dir',str(out)]
            if name == 'fixed_pose':
                command.append('--fixed-pose')
            report['arms'][name] = dict(output=str(out),status='running',command=command)
            save()
            subprocess.run(command,cwd=ROOT,check=True)
            evaluation = json.loads((out/'evaluation.json').read_text())
            report['arms'][name].update(status='complete',evaluation=evaluation)
            save()
        fixed,joint = [np.load(Path(report['arms'][name]['output'])/'comparison/lidar_arrays.npz') for name in ('fixed_pose','joint_ba')]
        np.testing.assert_array_equal(fixed['ranges'],joint['ranges'])
        common = fixed['support'] & joint['support']
        common_normal = common & fixed['truth_support'] & joint['truth_support']
        report['geometry_common_mask'] = dict(rays=int(common.sum()),normal_rays=int(common_normal.sum()),metrics={})
        for name, arrays in (('fixed_pose',fixed),('joint_ba',joint)):
            error = np.abs(arrays['depth']-arrays['ranges'])
            angle = np.degrees(np.arccos(np.abs((arrays['normal']*arrays['truth_normals']).sum(1)).clip(0,1)))
            report['geometry_common_mask']['metrics'][name] = dict(median_range_error_m=float(np.median(error[common])),
                median_normal_error_deg=float(np.median(angle[common_normal])))
        images = [cv2.imread(str(Path(report['arms'][name]['output'])/'comparison/render.jpg'))
                  for name in ('fixed_pose','joint_ba')]
        if any(image is None for image in images):
            raise OSError('Missing per-arm comparison rendering')
        height,width = images[0].shape[:2]
        assert images[1].shape == images[0].shape
        cell_w,cell_h = width//4,height//4
        for suffix,column in (('rgb',1),('depth',2),('normal',3)):
            rows = []
            for row in range(4):
                region = slice(row*cell_h,(row+1)*cell_h)
                cells = [images[0][region,:cell_w].copy()]
                for label,image in zip(('Fixed pose','Joint BA'),images):
                    cell = image[region,column*cell_w:(column+1)*cell_w].copy()
                    cell[:31] = 24
                    cv2.putText(cell,f'{label} | {suffix}',(8,21),cv2.FONT_HERSHEY_SIMPLEX,.53,(243,243,243),1,cv2.LINE_AA)
                    cells.append(cell)
                rows.append(np.hstack(cells))
            target = report_path.with_name(report_path.stem+'_'+suffix+'.jpg')
            if not cv2.imwrite(str(target),np.vstack(rows)):
                raise OSError(f'Cannot write {target}')
            report[suffix+'_comparison'] = str(target)
        report['status'] = 'complete'
    except BaseException as error:
        report.update(status='failed',error=str(error))
        raise
    finally:
        save()


if __name__ == '__main__':
    main()

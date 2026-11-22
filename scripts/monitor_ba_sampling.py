"""Read-only BA supervision monitor; never controls or starts training."""
import argparse
import csv
import json
from pathlib import Path
import signal
import time


def read_events(path):
    if not path.exists():return []
    lines=path.read_text().splitlines(keepends=True)
    # A concurrently appended partial line is not a committed BA event.
    return [json.loads(line) for line in lines if line.endswith('\n')]


def build_rows(events,reference,train_frames,focus):
    baseline={r['step']:r for r in reference};index={f:i for i,f in enumerate(train_frames)}
    rows=[];frames=[]
    for event in events:
        step=event['step'];base=baseline.get(step,{})
        data=event.get('ba_sampling',{});rgb=event.get('lookahead_rgb',{})
        planned=rgb.get('frames',base.get('lookahead_rgb',{}).get('frames',train_frames))
        active=set(data.get('ba_movable_frames',planned if not event.get('skipped') else []))
        accepted={r['frame'] for r in rgb.get('cameras',[]) if r['accepted']}
        groups=data.get('endpoint_groups',[])
        supported={f for f,i in index.items() if i<len(groups) and groups[i]>=6}
        patches=event.get('patches',0);rays=event.get('sh_rays',0)
        ref_patches=base.get('patches',0);ref_rays=base.get('sh_rays',0)
        weighted=data.get('weighted_patch_equivalent',float(patches))
        row=dict(step=step,patches=patches,gray_residuals=patches*5,
            ba_sh_weight=event.get('ba_sh_weight',.25),
            weighted_patch_equivalent=weighted,sh_rays=rays,
            weighted_sh_ray_equivalent=data.get('weighted_sh_ray_equivalent',float(rays)),
            reference_patches=ref_patches,reference_sh_rays=ref_rays,
            patch_ratio=patches/ref_patches if ref_patches else None,
            weighted_patch_ratio=weighted/ref_patches if ref_patches else None,
            sh_ratio=rays/ref_rays if ref_rays else None,
            planned_cameras=len(planned),movable_cameras=len(active),
            planned_cameras_with_six_groups=len(set(planned)&supported) if groups else None,
            movable_fraction=len(active)/len(planned) if planned else 0.,
            rgb_accepted_cameras=rgb.get('accepted',0),
            insufficient_planned_frames='|'.join(map(str,sorted(set(planned)-active))),
            return_band_m=data.get('return_band_m'),mean_patch_weight=data.get('mean_patch_weight'),
            mean_return_probability=data.get('mass_probability_sum',0.)/max(1,data.get('mass_rays',0)),
            sampling_seconds=data.get('sampling_seconds'),ba_seconds=event.get('seconds'),
            skipped=event.get('skipped',''))
        warnings=[]
        for key,threshold in [('patch_ratio',.5),('weighted_patch_ratio',.3),('sh_ratio',.5),('movable_fraction',.8)]:
            if key=='sh_ratio' and row['ba_sh_weight']==0:continue
            if row[key] is not None and row[key]<threshold:warnings.append(key)
        row['coverage_warnings']='|'.join(warnings);rows.append(row)
        for frame in focus:
            i=index.get(frame);groups=data.get('endpoint_groups',[]);source=data.get('source_patches',[])
            frames.append(dict(step=step,frame=frame,role='training' if i is not None else 'heldout_query',
                scheduled=frame in planned if i is not None else None,
                source_patches=source[i] if i is not None and i<len(source) else None,
                independent_groups=groups[i] if i is not None and i<len(groups) else None,
                movable=frame in active if i is not None else None,
                rgb_accepted=frame in accepted if i is not None else None))
    return rows,frames


def write_csv(path,rows):
    if not rows:return
    temporary=path.with_suffix('.tmp')
    with temporary.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    temporary.replace(path)


def plot_rows(directory,rows,frames,focus):
    if not rows:return
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    x=[r['step'] for r in rows]
    fig,axes=plt.subplots(3,1,figsize=(10,9),sharex=True,constrained_layout=True)
    for key,label,style in [('reference_patches','Reference gray patches','--'),('patches','Candidate gray patches','-'),
                            ('weighted_patch_equivalent','Weighted patch equivalent',':')]:
        axes[0].plot(x,[r[key] for r in rows],style,label=label)
    axes[0].set_ylabel('Patch count');axes[0].legend(fontsize=8);axes[0].grid(alpha=.2)
    for key,label,style in [('reference_sh_rays','Reference SH rays','--'),('sh_rays','Candidate SH rays','-'),
                            ('weighted_sh_ray_equivalent','Weighted SH equivalent',':')]:
        axes[1].plot(x,[r[key] for r in rows],style,label=label)
    axes[1].set_ylabel('Ray count');axes[1].legend(fontsize=8);axes[1].grid(alpha=.2)
    for key,label,style in [('planned_cameras','Planned cameras','--'),('planned_cameras_with_six_groups','At least6 source groups','-'),
                            ('rgb_accepted_cameras','RGB-accepted updates',':')]:
        axes[2].plot(x,[r[key] for r in rows],style,label=label)
    axes[2].set_ylabel('Camera count');axes[2].set_xlabel('Training iteration');axes[2].legend(fontsize=8);axes[2].grid(alpha=.2)
    fig.suptitle('BA supervision and camera coverage; warnings do not alter training')
    temp=directory/'ba_supervision.tmp';fig.savefig(temp,format='png',dpi=130);plt.close(fig);temp.replace(directory/'ba_supervision.png')
    train_focus=[f for f in focus if any(r['frame']==f and r['role']=='training' for r in frames)]
    matrix=np.full((len(train_focus),len(rows)),np.nan);lookup={(r['step'],r['frame']):r for r in frames}
    for i,f in enumerate(train_focus):
        for j,t in enumerate(x):
            value=lookup[t,f]['independent_groups']
            if value is not None:matrix[i,j]=value
    fig,ax=plt.subplots(figsize=(10,4.8),constrained_layout=True)
    im=ax.imshow(matrix,aspect='auto',interpolation='nearest',cmap='viridis',vmin=0,vmax=128)
    ax.set_yticks(range(len(train_focus)),train_focus)
    ticks=np.unique(np.linspace(0,len(x)-1,min(8,len(x)),dtype=int));ax.set_xticks(ticks,[x[i] for i in ticks])
    ax.set_xlabel('Training iteration');ax.set_ylabel('Training frame')
    ax.set_title('Distinct source groups per frame; <6 insufficient, heldout queries excluded')
    fig.colorbar(im,ax=ax,label='Source groups (display capped at128)')
    temp=directory/'focus_ba_groups.tmp';fig.savefig(temp,format='png',dpi=130);plt.close(fig);temp.replace(directory/'focus_ba_groups.png')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True);parser.add_argument('--reference-run',type=Path,required=True)
    parser.add_argument('--study',type=Path,required=True)
    parser.add_argument('--frames',type=int,nargs='+',default=[94,*range(175,186)])
    args=parser.parse_args();run=args.run.resolve();out=run/'pose_parameterization_comparison';out.mkdir(exist_ok=True)
    reference=read_events(args.reference_run/'pose_updates.jsonl');count=-1
    def stop(signum,frame):raise KeyboardInterrupt('Monitor stopped; training is untouched')
    signal.signal(signal.SIGTERM,stop)
    while True:
        record=json.loads((run/'run.json').read_text());study=json.loads(args.study.read_text())
        terminal=(record['status'] in ('complete','interrupted','failed','stopped','evaluation_failed') or
                  study['status'] in ('failed','stopped','complete'))
        events=read_events(run/'pose_updates.jsonl')
        if len(events)!=count or terminal:
            rows,frames=build_rows(events,reference,record['train_frames'],args.frames)
            write_csv(out/'ba_supervision.csv',rows);write_csv(out/'focus_ba_coverage.csv',frames)
            plot_rows(out,rows,frames,args.frames)
            status=dict(status='finished' if terminal else 'monitoring',training_status=record['status'],
                ba_rounds=len(rows),latest=rows[-1] if rows else None,
                warning_rounds=[r['step'] for r in rows if r['coverage_warnings']],
                heldout_queries='No training-BA observations expected; localized after map training',
                training_control='Read-only; never starts, stops or changes training')
            temp=out/'ba_monitor_status.tmp';temp.write_text(json.dumps(status,indent=2)+'\n');temp.replace(out/'ba_monitor_status.json')
            for row in rows[max(0,count):]:print(json.dumps(row),flush=True)
            count=len(events)
        if terminal:break
        time.sleep(10)


if __name__=='__main__':main()

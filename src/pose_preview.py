"""Compact exported camera-frustum previews, blue all poses/red map selections."""
from pathlib import Path

import numpy as np


def frustum_segments(poses, intrinsics, image_size, length):
    """World-space pyramid edges for OpenCV world-to-camera poses."""
    width,height=image_size
    uv=np.array([[0.,0.,1.],[width-1.,0.,1.],[width-1.,height-1.,1.],[0.,height-1.,1.]])
    rays=uv@np.linalg.inv(intrinsics).T
    corners=rays*length/rays[:,2:]
    local=np.vstack((np.zeros((1,3)),corners))
    c2w=np.linalg.inv(poses)
    world=np.einsum('nij,kj->nki',c2w[:,:3,:3],local)+c2w[:,None,:3,3]
    edges=np.array([[0,1],[0,2],[0,3],[0,4],[1,2],[2,3],[3,4],[4,1]])
    return world[:,edges]


def _write_pose_preview(path, poses, initial, intrinsics, image_size, selected_frames, *, iteration, interval,whitelist=False,lookahead=False):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from mpl_toolkits.mplot3d.art3d import Line3DCollection

    poses=np.asarray(poses);initial=np.asarray(initial)
    selected=np.asarray(selected_frames,dtype=int)
    reference_centers=np.linalg.inv(initial)[:,:3,3]
    origin=reference_centers.mean(0)
    span=max(float(np.ptp(reference_centers,axis=0).max()),1.)
    edges=frustum_segments(poses,np.asarray(intrinsics),image_size,length=.015*span)-origin
    fig=plt.figure(figsize=(8,6.5),dpi=150)
    ax=fig.add_subplot(111,projection='3d')
    ax.add_collection3d(Line3DCollection(edges.reshape(-1,2,3),colors='#2A65CE',linewidths=.4,alpha=.28))
    if len(selected):
        ax.add_collection3d(Line3DCollection(edges[selected].reshape(-1,2,3),colors='#D93025',linewidths=.65,alpha=.9))
    centers=np.linalg.inv(poses)[:,:3,3]-origin
    ax.scatter(*centers.T,s=2,color='#2A65CE',alpha=.35,depthshade=False)
    if len(selected):ax.scatter(*centers[selected].T,s=4,color='#D93025',alpha=.9,depthshade=False)
    # Fixed reference bounds make successive previews comparable; extend only
    # when a real pose/frustum moves outside them, so outliers are not hidden.
    reference=reference_centers-origin
    low=np.minimum(reference.min(0)-.06*span,edges.reshape(-1,3).min(0))
    high=np.maximum(reference.max(0)+.06*span,edges.reshape(-1,3).max(0))
    ax.set_xlim(low[0],high[0]);ax.set_ylim(low[1],high[1]);ax.set_zlim(low[2],high[2])
    ax.set_box_aspect(high-low)
    ax.view_init(elev=25,azim=-65)
    ax.set_xlabel('X (m)');ax.set_ylabel('Y (m)');ax.set_zlabel('Z (m)')
    ax.tick_params(labelsize=7)
    ax.legend(handles=[Line2D([0],[0],color='#2A65CE',lw=1,label=f'All cameras ({len(poses)})'),
        Line2D([0],[0],color='#D93025',lw=1,label=f'Next map interval ({len(selected)})' if lookahead else f'Map whitelist ({len(selected)})' if whitelist else f'Used for map training ({len(selected)})')],
        loc='upper left',fontsize=8,framealpha=.9)
    ax.set_title(f'Iteration {iteration:,} | '+('look-ahead interval ' if lookahead else 'whitelist valid for ' if whitelist else 'map-sampling interval ')+f'{interval[0]:,}-{interval[1]:,}',fontsize=10)
    fig.text(.5,.025,'Current poses; red = '+('planned cameras, including RGB rollbacks' if lookahead else 'current hard whitelist' if whitelist else 'actually sampled training views')+', blue = all cameras. Axes relative to initial trajectory mean.',
             ha='center',fontsize=7,color='.3')
    fig.subplots_adjust(left=0,right=.94,bottom=.08,top=.92)
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(path,facecolor='white');plt.close(fig)


def write_pose_preview(*args,**kwargs):
    # Diagnostic plotting (including first imports) must not change training RNG.
    import random
    numpy_state=np.random.get_state();python_state=random.getstate()
    try:return _write_pose_preview(*args,**kwargs)
    finally:
        np.random.set_state(numpy_state);random.setstate(python_state)

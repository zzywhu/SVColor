"""Camera-only factorization C_i = E * B_i, with fixed physical LiDAR geometry.

E is a shared camera–LiDAR extrinsic (LiDAR -> camera transform), and B_i
is an auxiliary world -> LiDAR pose copy used only by the camera optimizer.
Fixing one B_i removes the six-dimensional decomposition gauge. No extra
trajectory prior is introduced: the camera objective is unchanged.
"""
import numpy as np
from scipy.sparse import coo_matrix


def adjoint(transform):
    """SE(3) adjoint for tangent order [rotation, translation]."""
    r=transform[:3,:3];x,y,z=transform[:3,3]
    skew=np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]])
    result=np.zeros((6,6));result[:3,:3]=r;result[3:,3:]=r;result[3:,:3]=skew@r
    return result


class ExtrinsicBodyPoses:
    def __init__(self, initial_poses, initial_extrinsic, anchor=0):
        self.initial_extrinsic=np.asarray(initial_extrinsic,dtype=float).copy()
        self.anchor=int(anchor)
        self.count=len(initial_poses)
        if self.count<1 or not 0<=self.anchor<self.count:
            raise ValueError('Invalid auxiliary-pose anchor')
        self.anchor_body=np.linalg.inv(self.initial_extrinsic)@initial_poses[self.anchor]
        self.inverse_anchor_body=np.linalg.inv(self.anchor_body)
        self.others=np.setdiff1d(np.arange(self.count),[self.anchor])

    def decompose(self, poses):
        if len(poses)!=self.count:
            raise ValueError('Factorization camera count changed')
        extrinsic=poses[self.anchor]@self.inverse_anchor_body
        bodies=np.linalg.inv(extrinsic)@poses
        return extrinsic,bodies

    def tangent_map(self, poses):
        """Analytic camera tangents: dc_i = de + Ad(E) db_i."""
        extrinsic,_=self.decompose(poses)
        a=adjoint(extrinsic)
        rows=[];cols=[];values=[]
        for i in range(self.count):
            rows.extend((6*i+np.arange(6)).tolist());cols.extend(range(6));values.extend([1.]*6)
        rr,cc=np.nonzero(a)
        for slot,i in enumerate(self.others):
            rows.extend((6*i+rr).tolist());cols.extend((6*(slot+1)+cc).tolist());values.extend(a[rr,cc].tolist())
        return coo_matrix((values,(rows,cols)),shape=(6*self.count,6*self.count)).tocsr()

    def retract(self, poses, camera_step):
        from src.pose_solver import left_increment
        extrinsic,bodies=self.decompose(poses)
        shared_step=camera_step[self.anchor]
        body_step=(camera_step-shared_step)@np.linalg.inv(adjoint(extrinsic)).T
        updated_extrinsic=left_increment(extrinsic,shared_step)
        for i in self.others:
            bodies[i]=left_increment(bodies[i],body_step[i])
        bodies[self.anchor]=self.anchor_body
        return updated_extrinsic@bodies

    def active_view(self, indices):
        return ActiveExtrinsicBodyPoses(self,indices)


class ActiveExtrinsicBodyPoses:
    """Free camera subset with shared E; other camera poses stay exactly fixed.

    When E moves, inactive auxiliary bodies compensate it. If the gauge anchor
    is inactive its fixed camera and body also fix E for this solve.
    """
    def __init__(self,parent,indices):
        self.parent=parent;self.active=np.unique(np.asarray(indices,dtype=int))
        if not len(self.active) or (self.active<0).any() or (self.active>=parent.count).any():
            raise ValueError('Expected nonempty valid active camera indices')
        self.inactive=np.setdiff1d(np.arange(parent.count),self.active)
        columns=[]
        if parent.anchor in self.active:columns.extend(range(6))
        for slot,i in enumerate(parent.others):
            if i in self.active:columns.extend(range(6*(slot+1),6*(slot+2)))
        self.columns=np.asarray(columns)

    def tangent_map(self,poses):
        matrix=self.parent.tangent_map(poses)[:,self.columns].tolil()
        matrix[(6*self.inactive[:,None]+np.arange(6)).ravel(),:]=0
        return matrix.tocsr()

    def retract(self,poses,camera_step):
        step=camera_step.copy();step[self.inactive]=0
        result=self.parent.retract(poses,step)
        result[self.inactive]=poses[self.inactive]
        return result

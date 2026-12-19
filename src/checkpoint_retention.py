"""Keep recent complete native checkpoint groups after a successful save."""
import re
from pathlib import Path


def retain_checkpoints(directory,current,keep=1,required=('model','optim')):
    directory=Path(directory)
    if keep<0:raise ValueError('Checkpoint retention must be nonnegative')
    if keep==0:return []
    groups={}
    for path in directory.glob('iter*_*.pt'):
        match=re.fullmatch(r'iter(\d{6,})_(model|optim|svcolor)\.pt',path.name)
        if match:groups.setdefault(int(match[1]),{})[match[2]]=path
    if not set(required)<=groups.get(current,{}).keys():return []
    complete=sorted((step for step,files in groups.items() if step<=current and set(required)<=files.keys()),reverse=True)
    oldest=min(complete[:keep]);removed=[]
    for step,files in groups.items():
        if step<oldest:
            for path in files.values():path.unlink();removed.append(path.name)
    return sorted(removed)

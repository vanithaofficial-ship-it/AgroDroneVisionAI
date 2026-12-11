import numpy as np
from agrodronevision.core import indices,pseudo_mask
from agrodronevision.temporal import alarms,moran

def test_indices():
    x=np.ones((5,8,8),np.float32); assert np.allclose(indices(x,False),0)
def test_healthy_mask():
    x=np.ones((5,8,8)); assert not pseudo_mask(x,x[0],0).any()
def test_causal():
    r=np.r_[np.zeros(5),np.ones(8)*8]; v=-r; a=alarms(r,v,[0,0],[1,1]); assert a; assert alarms(r[:9],v[:9],[0,0],[1,1])==[x for x in a if x['alarm_index']<9]
def test_moran():
    assert np.isclose(moran([0,1],[[0,1],[1,0]]),-1)

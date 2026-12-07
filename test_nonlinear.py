import numpy as np
from scipy.optimize import brentq
from nonlinear import NonlinearCircuit

def test_diode_dc():
    s=NonlinearCircuit('V1 in 0 1\nR1 in out 1000\nD1 out 0 1e-12 .02585')
    ref=brentq(lambda v:(1-v)/1000-1e-12*np.expm1(v/.02585),0,1)
    assert abs(s.dc()[s.nodes['out']]-ref)<1e-7

def test_mos_dc_and_gain():
    s=NonlinearCircuit('V1 vdd 0 5\nV2 gate 0 2\nR1 vdd out 1000\nM1 out gate 0 .001 1 0')
    x=s.dc();assert abs(x[s.nodes['out']]-4.5)<1e-6
    b=np.zeros_like(s.rhs);b[-1]=1
    assert abs(s.ac([1],b,x)[0,s.nodes['out']]+1)<1e-6

def test_jacobian():
    s=NonlinearCircuit('V1 in 0 2\nR1 in out 1000\nD1 out 0 1e-12 .02585\nM1 in out 0 .001 .2 .01')
    x=s.dc();f,J=s.nonlinear_terms(x);h=1e-6
    for i in range(len(x)):
        d=np.eye(len(x))[i]*h
        fd=(s.nonlinear_terms(x+d)[0]-s.nonlinear_terms(x-d)[0])/(2*h)
        assert np.allclose(fd,J.toarray()[:,i],rtol=1e-5,atol=1e-8)

def test_adaptive_rc():
    s=NonlinearCircuit('V1 in 0 1\nR1 in out 1000\nC1 out 0 1e-6')
    t,x=s.adaptive_transient(.005,.0001,atol=1e-7,rtol=1e-4)
    assert t[-1]==.005 and max(abs(x[:,s.nodes['out']]-(1-np.exp(-t/.001))))<.003

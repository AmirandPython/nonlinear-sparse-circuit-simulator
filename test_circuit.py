import numpy as np
from circuit import Circuit

def test_divider():
    c=Circuit('V1 in 0 10\nR1 in out 1000\nR2 out 0 1000')
    assert np.isclose(c.dc()[c.nodes['out']],5)

def test_rc_ac():
    c=Circuit('V1 in 0 1\nR1 in out 1000\nC1 out 0 1e-6'); f=np.geomspace(10,1e5,30)
    expected=1/(1+2j*np.pi*f*1e-3)
    assert np.allclose(c.ac(f)[:,c.nodes['out']],expected)

def test_rc_transient():
    c=Circuit('V1 in 0 1\nR1 in out 1000\nC1 out 0 1e-6');t,x=c.transient(1e-5,500)
    assert np.max(abs(x[:,c.nodes['out']]-(1-np.exp(-t/1e-3))))<0.002

def test_rl_ac():
    c=Circuit('V1 in 0 1\nR1 in out 10\nL1 out 0 0.001');f=np.geomspace(10,1e5,30); z=2j*np.pi*f*.001
    assert np.allclose(c.ac(f)[:,c.nodes['out']],z/(10+z))

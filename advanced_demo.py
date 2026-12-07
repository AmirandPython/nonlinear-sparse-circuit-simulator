from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import brentq
from nonlinear import NonlinearCircuit
p=Path('results');p.mkdir(exist_ok=True)
s=NonlinearCircuit('V1 in 0 1\nR1 in out 1000\nD1 out 0 1e-12 .02585');ref=brentq(lambda v:(1-v)/1000-1e-12*np.expm1(v/.02585),0,1);actual=s.dc()[s.nodes['out']]
r=NonlinearCircuit('V1 in 0 1\nR1 in out 1000\nC1 out 0 1e-6');t,x=r.adaptive_transient(.005,.0001,atol=1e-7,rtol=1e-4);err=max(abs(x[:,r.nodes['out']]-(1-np.exp(-t/.001))))
m=NonlinearCircuit('V1 vdd 0 5\nV2 gate 0 2\nR1 vdd out 1000\nM1 out gate 0 .001 1 0');gain=m.ac([1],np.array([0,0,0,0,1.]))[0,m.nodes['out']]
fig,ax=plt.subplots(1,2,figsize=(10,4),layout='constrained');v=np.linspace(0,.7,400);ax[0].plot(v,1e3*1e-12*np.expm1(v/.02585),label='Shockley current');ax[0].plot(v,1-v,label='Resistor load line');ax[0].scatter([actual],[1-actual],label='Newton DC solution');ax[0].set(xlabel='Diode voltage (V)',ylabel='Current (mA)',ylim=(0,1.1));ax[0].legend();ax[1].plot(t*1e3,1-np.exp(-t/.001),label='Analytical RC');ax[1].plot(t*1e3,x[:,r.nodes['out']],ls='--',label='Adaptive integration');ax[1].set(xlabel='Time (ms)',ylabel='Voltage (V)');ax[1].legend();fig.savefig(p/'nonlinear_validation.png',dpi=150)
msg=f'Diode DC error (V): {abs(ref-actual):.9g}\nNMOS small-signal gain: {gain}\nAdaptive RC max error (V): {err:.9g}\nAccepted steps: {len(t)-1}\n';(p/'nonlinear_validation.txt').write_text(msg);print(msg)

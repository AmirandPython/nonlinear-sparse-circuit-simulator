from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from circuit import Circuit
out=Path('results');out.mkdir(exist_ok=True)
c=Circuit('V1 in 0 1\nR1 in out 1000\nC1 out 0 1e-6'); i=c.nodes['out']; f=np.geomspace(10,1e5,150);h=c.ac(f)[:,i];exact=1/(1+2j*np.pi*f*1e-3)
t,x=c.transient(1e-5,500);v=x[:,i];target=1-np.exp(-t/1e-3)
fig,ax=plt.subplots(1,2,figsize=(10,4));ax[0].semilogx(f,20*np.log10(abs(h)),label='MNA');ax[0].semilogx(f,20*np.log10(abs(exact)),'--',label='Analytic');ax[0].set(xlabel='Frequency (Hz)',ylabel='Gain (dB)',title='RC low-pass response');ax[0].legend();ax[1].plot(t*1e3,v,label='Backward Euler');ax[1].plot(t*1e3,target,'--',label='Analytic');ax[1].set(xlabel='Time (ms)',ylabel='Voltage (V)',title='Step response');ax[1].legend();fig.tight_layout();fig.savefig(out/'rc-validation.png',dpi=160)
report=f'Max AC complex error: {np.max(abs(h-exact)):.3e}\nMax transient voltage error: {np.max(abs(v-target)):.6f} V\n';print(report);(out/'validation.txt').write_text(report)

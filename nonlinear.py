"""Sparse nonlinear MNA: Shockley diodes, square-law NMOS and damped Newton.
All values are SI. NMOS bulk tied to source; no parasitic capacitances.
"""
import numpy as np
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve
from circuit import Circuit

class NonlinearCircuit(Circuit):
    def __init__(self, netlist):
        linear=[]; nonlinear=[]; nodes=set(); known=set(); names=set()
        for raw in netlist.splitlines():
            line=raw.split('#',1)[0].strip()
            if not line: continue
            fields=line.split(); name=fields[0]; kind=name[0].upper()
            if name in names: raise ValueError('Duplicate component')
            names.add(name)
            if kind=='D':
                _,p,n,Is,nvt=fields; params=tuple(map(float,(Is,nvt)))
                if min(params)<=0: raise ValueError('Invalid diode')
                nonlinear.append((kind,(p,n),params));nodes.update((p,n))
            elif kind=='M':
                _,d,g,s,beta,vt,lam=fields;params=tuple(map(float,(beta,vt,lam)))
                if params[0]<=0 or params[1]<0 or params[2]<0: raise ValueError('Invalid MOSFET')
                nonlinear.append((kind,(d,g,s),params));nodes.update((d,g,s))
            else:
                linear.append(line);known.update(fields[1:3])
        # Explicit tiny shunt establishes node indexing and regularizes floating nodes.
        for i,n in enumerate(sorted(nodes-{'0'})):
            name=f'R__gmin{i}'
            while name in names: name+='x'
            linear.append(f'{name} {n} 0 1e12')
        super().__init__('\n'.join(linear));self.devices=nonlinear
    def nonlinear_terms(self,x):
        f=np.zeros_like(x,dtype=float);J=lil_matrix(self.G.shape)
        def v(n): return x[self.nodes[n]] if n!='0' else 0.
        def stamp(p,n,current,grad):
            for node,sgn in [(p,1),(n,-1)]:
                if node=='0': continue
                i=self.nodes[node];f[i]+=sgn*current
                for q,d in grad.items():
                    if q!='0': J[i,self.nodes[q]]+=sgn*d
        for kind,term,params in self.devices:
            if kind=='D':
                p,n=term;Is,nvt=params;z=(v(p)-v(n))/nvt
                # C1 linear continuation above exp(40) to prevent overflow.
                e=np.exp(min(z,40));cur=Is*(e*(1+max(z-40,0))-1);gd=Is*e/nvt
                grad={};grad[p]=grad.get(p,0)+gd;grad[n]=grad.get(n,0)-gd
                stamp(p,n,cur,grad)
            else:
                d,g,s=term; beta,vt,lam=params
                vd,vg,vs=v(d),v(g),v(s);sign=1
                if vd<vs: d,s=s,d;vd,vs=vs,vd
                over=vg-vs-vt;ds=vd-vs
                if over<=0: cur=gm=gds=0.
                elif ds<over:
                    base=beta*(over*ds-.5*ds**2);cur=base*(1+lam*ds);gm=beta*ds*(1+lam*ds);gds=beta*(over-ds)*(1+lam*ds)+lam*base
                else:
                    base=.5*beta*over**2;cur=base*(1+lam*ds);gm=beta*over*(1+lam*ds);gds=lam*base
                grad={}
                for q,der in [(d,gds),(g,gm),(s,-gm-gds)]:grad[q]=grad.get(q,0)+der
                stamp(d,s,cur,grad)
        return f,J.tocsc()
    def solve_nonlinear(self,A,b,initial=None,tol=1e-10,max_iter=100):
        x=np.zeros_like(b,dtype=float) if initial is None else np.array(initial,dtype=float,copy=True)
        for _ in range(max_iter):
            f,J=self.nonlinear_terms(x);r=A@x+f-b; norm=np.linalg.norm(r,np.inf)
            if norm<tol: return x
            delta=spsolve(A+J,-r)
            if not np.all(np.isfinite(delta)): raise RuntimeError('Singular Newton Jacobian')
            alpha=1.
            while alpha>=2**-24:
                trial=x+alpha*delta;ft,_=self.nonlinear_terms(trial)
                if np.linalg.norm(A@trial+ft-b,np.inf)<norm: x=trial;break
                alpha*=.5
            else: raise RuntimeError('Newton line search failed')
        raise RuntimeError('Newton iterations exhausted')
    def dc(self):
        x=np.zeros_like(self.rhs)
        for a in np.linspace(.05,1,20): x=self.solve_nonlinear(self.G,a*self.rhs,x)
        return x
    def ac(self,frequencies,excitation=None,bias=None):
        bias=self.dc() if bias is None else bias;_,J=self.nonlinear_terms(bias)
        b=self.rhs if excitation is None else np.asarray(excitation)
        return np.array([spsolve(self.G+J+2j*np.pi*f*self.C,b) for f in frequencies])
    def transient(self,dt,steps,initial=None,source=None):
        if dt<=0 or steps<1: raise ValueError('Invalid time grid')
        x=np.zeros_like(self.rhs) if initial is None else np.array(initial,dtype=float)
        hist=[x.copy()];A=self.G+self.C/dt
        for i in range(1,steps+1):
            b=self.rhs if source is None else np.asarray(source(i*dt));x=self.solve_nonlinear(A,b+self.C@x/dt,x);hist.append(x.copy())
        return np.arange(steps+1)*dt,np.array(hist)
    def adaptive_transient(self,t_end,dt,initial=None,source=None,atol=1e-5,rtol=1e-3):
        """Backward Euler step doubling; error norm over all MNA unknowns."""
        if min(t_end,dt,atol,rtol)<=0: raise ValueError('Positive arguments required')
        x=np.zeros_like(self.rhs) if initial is None else np.array(initial,dtype=float);t=0.;ts=[t];xs=[x.copy()];h=dt
        def advance(y,t,h):
            b=self.rhs if source is None else np.asarray(source(t+h));return self.solve_nonlinear(self.G+self.C/h,b+self.C@y/h,y)
        for _ in range(200000):
            if t>=t_end: return np.array(ts),np.array(xs)
            h=min(h,t_end-t)
            if h<1e-14*max(1,t_end): raise RuntimeError('Time step underflow')
            full=advance(x,t,h);half=advance(x,t,h/2);fine=advance(half,t+h/2,h/2)
            err=np.max(abs(fine-full)/(atol+rtol*np.maximum(abs(fine),abs(x))))
            if err<=1: t+=h;x=fine;ts.append(t);xs.append(x.copy())
            h*=np.clip(.9/max(err,1e-12)**.5,.2,2.)
        raise RuntimeError('Step budget exhausted')

"""Linear RLC modified nodal analysis: sparse DC, AC and backward-Euler transient."""
import numpy as np
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve

class Circuit:
    def __init__(self,netlist):
        self.parts=[]; nodes={}
        for raw in netlist.splitlines():
            line=raw.split('#',1)[0].strip()
            if not line: continue
            name,p,n,val=line.split(); kind=name[0].upper(); value=float(val)
            if kind not in 'RCLVI' or (kind in 'RCL' and value<=0): raise ValueError(line)
            if any(name==part[0] for part in self.parts): raise ValueError('Duplicate component')
            for node in (p,n):
                if node!='0' and node not in nodes: nodes[node]=len(nodes)
            self.parts.append((name,p,n,value))
        self.nodes=nodes; branches={name:i+len(nodes) for i,name in enumerate([p[0] for p in self.parts if p[0][0].upper() in 'VL'])}
        size=len(nodes)+len(branches); g=lil_matrix((size,size)); c=lil_matrix((size,size)); self.rhs=np.zeros(size)
        def add(mat,i,j,v):
            if i is not None and j is not None: mat[i,j]+=v
        for name,p,n,value in self.parts:
            i,j=nodes.get(p),nodes.get(n); kind=name[0].upper()
            if kind in 'RC':
                mat,v=(g,1/value) if kind=='R' else (c,value)
                for x,y,sign in [(i,i,1),(j,j,1),(i,j,-1),(j,i,-1)]: add(mat,x,y,sign*v)
            elif kind=='I':
                if i is not None:self.rhs[i]-=value
                if j is not None:self.rhs[j]+=value
            else:
                k=branches[name]
                for x,sign in [(i,1),(j,-1)]:add(g,x,k,sign);add(g,k,x,sign)
                if kind=='V': self.rhs[k]=value
                else: c[k,k]-=value
        self.G=g.tocsc();self.C=c.tocsc()

    def dc(self): return spsolve(self.G,self.rhs)
    def ac(self,frequencies):
        return np.array([spsolve(self.G+2j*np.pi*f*self.C,self.rhs) for f in frequencies])
    def transient(self,dt,steps,initial=None,source=None):
        if dt<=0 or steps<1: raise ValueError('Invalid time grid')
        x=np.zeros_like(self.rhs) if initial is None else np.array(initial,dtype=float)
        from scipy.sparse.linalg import factorized
        solve=factorized(self.G+self.C/dt); hist=[x.copy()]
        for k in range(1,steps+1):
            rhs=self.rhs if source is None else np.asarray(source(k*dt))
            x=solve(rhs+self.C@x/dt);hist.append(x.copy())
        return np.arange(steps+1)*dt,np.array(hist)

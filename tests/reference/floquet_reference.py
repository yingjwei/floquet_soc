"""Independent convention checks. Run python floquet_reference.py [--dump reference.npz].
Requires NumPy and SciPy. No project imports. Energies in eV, time phase x=omega*t.
"""
import argparse
import numpy as np
from scipy.linalg import expm
from scipy.special import jv

def require(name, value, limit):
    print(f"{name}: {value:.10g} (limit {limit:g})")
    if not np.isfinite(value) or value > limit:
        raise ValueError(name)

def main(dump=None):
    out = {}
    eta, a_nm, photon = .2, 1.299727708, 1.5
    gamma = 2*np.pi*eta
    print("eta, gamma, E[V/nm] for phase=2pi*eta:",eta,gamma,gamma*photon/a_nm)
    # A nontrivial phase on a single bond, independent of the rotating spin test.
    x = 2*np.pi*np.arange(4096)/4096
    u,v = .73,-.41
    p = np.arange(-8,9)
    z = np.exp(1j*(u*np.cos(x)+v*np.sin(x)))
    b = (1j)**p*jv(p,np.hypot(u,v))*np.exp(-1j*p*np.arctan2(v,u))
    require("bond Fourier max error",np.max(abs(np.fft.fft(z)[p]/len(x)-b)),1e-13)
    out.update(p=p,bond=b)
    # H_s=g(cos x sigma_x + s sin x sigma_y). H=Sum_p H_p exp(i p x).
    # Compare matrix elements as well as sorted eigenvalues.
    g,W = .1,2.
    sz = np.diag([1.,-1.])
    delta = 2*g*g/(np.hypot(W,2*g)+W)
    for s in [1,-1]:
        key = "plus" if s==1 else "minus"
        def H(t):
            z=g*np.exp(-1j*s*t)
            return np.array([[0,z],[z.conjugate(),0]])
        f=np.fft.fft(np.array([H(t) for t in x]),axis=0)/len(x)
        hp,hm=f[1],f[-1]
        vv=f[0]+(hp@hm-hm@hp)/W
        require(key+" vv matrix",np.max(abs(vv+s*g*g/W*sz)),1e-13)
        m=np.arange(-2,3)
        F=np.block([[f[i-j]+(i*W*np.eye(2) if i==j else 0) for j in m] for i in m])
        e,V=np.linalg.eigh(F)
        keep=np.flatnonzero(abs(e)<W/2)
        if len(keep)!=2: raise ValueError("unexpected replica count")
        require(key+" Sambe",max(abs(e[keep]-np.array([-delta,delta]))),1e-13)
        pol=np.real(np.vdot(V[:,keep[0]],np.kron(np.eye(len(m)),sz)@V[:,keep[0]]))
        require(key+" lower spin",abs(pol-s*W/np.hypot(W,2*g)),1e-13)
        n=2048
        U=np.eye(2,dtype=complex)
        for t in 2*np.pi*(np.arange(n)+.5)/n:
            U=expm(-2j*np.pi*H(t)/(n*W))@U
        q=np.sort(-W*np.angle(np.linalg.eigvals(U))/(2*np.pi))
        require(key+" evolution",max(abs(q-e[keep])),5e-9)
        print(key,"vv diagonal",vv.diagonal().real,"exact",e[keep],"lower <sz>",pol)
        out.update({key+"_"+k:r for k,r in dict(Hp=hp,Hm=hm,vv=vv,F=F,U=U,exact=e[keep],pol=pol).items()})
    if dump: np.savez(dump,**out)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dump",help="optional new .npz path")
    args=parser.parse_args()
    if args.dump:
        with open(args.dump,"xb") as file: main(file)
    else: main()

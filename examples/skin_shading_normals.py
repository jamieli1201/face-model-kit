# REFERENCE from an earlier build, not a standalone tool. Paths, photo keys and .npz inputs belong to that build.
# Read it for the method and settings, then adapt it. Lighting solve, skin colour and shading-derived normals.
import sys;_a=sys.argv[1:]
sys.path.insert(0,'PATH/TO/SCRIPTS');sys.argv=['x']
from tex2 import *
V=load(_a[0]);S=1024;ks=order
P=np.zeros((TS2,TS2,3),np.float32);P[ok2]=(V[:NV][tr2]*B2[...,None]).sum(1);N0=np.zeros((TS2,TS2,3),np.float32);n=vnorm(V[:NV],T);N0[ok2]=(n[tr2]*B2[...,None]).sum(1);RW=np.zeros((TS2,TS2,3),np.float32);RW[ok2]=(raw[:NV][tr2]*B2[...,None]).sum(1)
sm=lambda A:cv2.resize(A,(S,S),interpolation=cv2.INTER_AREA)
N=sm(N0);nl_=np.linalg.norm(N,axis=2,keepdims=True);N=np.where(nl_>.05,N/(nl_+1e-9),np.array([0,0,1.],np.float32)).astype(np.float32);RS=sm(RW)
lin=lambda A:(A.astype(np.float32)/255)**2.2+.002
def Y(N):
    x,y,z=N[...,0],N[...,1],N[...,2];return np.stack([np.ones_like(x),x,y,z,x*y,x*z,y*z,x*x-y*y,3*z*z-1],-1).astype(np.float32)
qual=dict(pq);qual.update({});l={};w={}
facem=(RS[...,2]>1.5)&(RS[...,1]>-9.5)
for k in ks:
    u=np.load(W2+f'u2_{k}.npz');A=lin(u['A']);W_=u['w'].astype(np.float32)/255;W_=np.where(u['L'],W_*.6,W_)*cv2.erode((W_>.02).astype(np.uint8),np.ones((13,13),np.uint8))
    if k==P3:W_=W_*(RW[...,2]<6.2)
    ww=sm(W_);l[k]=np.log(sm(A*W_[...,None])/(ww[...,None]+1e-6)+1e-4);w[k]=ww*(ww>.05)*qual[k]*facem
cheek=(np.abs(RS[...,1]+1.5)<2.5)&(RS[...,2]>4)&(np.abs(RS[...,0])>2.6)
T_=np.zeros((S,S,3),np.float32);sh={};Yb=Y(N)
for it in range(14):
    st=[]
    for k in ks:
        m=w[k]>.02;W_=w[k][m];tgt=np.exp(l[k][m]-T_[m]);r=1.
        if k in sh:pr=np.clip(Yb[m]@sh[k],.01,None);r=1/(1+(np.abs(np.log(tgt.clip(1e-4))-np.log(pr)).mean(1)/.15)**2)
        A=Yb[m]*np.sqrt(W_*r)[:,None];reg=np.diag([1e-3]+[2]*3+[12]*5)*(W_.sum()/2e4);sh[k]=np.linalg.solve(A.T@A+reg,A.T@(tgt*np.sqrt(W_*r)[:,None]));st.append(l[k]-np.log(np.clip(Yb@sh[k],.02,None)))
    st=np.array(st);WW=np.array([w[k] for k in ks]);c_=T_ if it else np.average(st,axis=0,weights=WW[...,None].repeat(3,-1)+1e-9)
    for _ in range(4):
        q_=WW/(1+(np.abs(st-c_).mean(-1)/.12)**2)+1e-9;c_=(st*q_[...,None]).sum(0)/q_.sum(0)[...,None]
    T_=(c_-np.median(c_[cheek&(WW.sum(0)>1)],0)).astype(np.float32)
res=np.sqrt((q_*((st-T_).mean(-1)**2)).sum(0)/q_.sum(0));cov=WW.sum(0);print('log residual before normals',res[facem&(cov>1)].mean())
# ---- photometric stereo: tilt normals so shading in all photos agrees
NN=N.copy();alb=T_.mean(-1)
t1=np.cross(np.dstack([np.zeros((S,S)),np.ones((S,S)),np.zeros((S,S))]),N);t1/=np.linalg.norm(t1,axis=2,keepdims=True)+1e-9;t2=np.cross(N,t1);tilt=np.zeros((S,S,2),np.float32);da=np.zeros((S,S),np.float32)
sig=float(_a[1]) if len(_a)>1 else 2.2;prior=float(_a[2]) if len(_a)>2 else .35
lum=lambda A:A@np.array([.2,.5,.3],np.float32)
G=lambda a,s_:cv2.GaussianBlur(a.astype(np.float32),(0,0),s_)
for it in range(10):
    NN=N+tilt[...,:1]*t1+tilt[...,1:]*t2;NN/=np.linalg.norm(NN,axis=2,keepdims=True)+1e-9
    H=np.zeros((S,S,3,3),np.float32);g=np.zeros((S,S,3),np.float32);R2=0;Wt=0;Yn=Y(NN)
    for k in ks:
        L_=lum(sh[k]);s0=np.clip(Yn@L_,.05,None);x,y,z=NN[...,0],NN[...,1],NN[...,2]
        gx=L_[1]+L_[4]*y+L_[5]*z+2*L_[7]*x;gy=L_[2]+L_[4]*x+L_[6]*z-2*L_[7]*y;gz=L_[3]+L_[5]*x+L_[6]*y+6*L_[8]*z;gr=np.dstack([gx,gy,gz])/s0[...,None]
        J=np.dstack([np.ones((S,S)),(gr*t1).sum(2),(gr*t2).sum(2)]).astype(np.float32);r=np.where(w[k]>0,(l[k]@np.array([.2,.5,.3],np.float32))-lum(T_)-da-np.log(s0),0);ww=w[k]/(1+(r/.10)**2);R2=R2+w[k]*r*r;Wt=Wt+w[k]
        H+=ww[...,None,None]*J[...,None]*J[...,None,:];g+=ww[...,None]*J*r[...,None]
    for a in range(3):
        g[...,a]=G(g[...,a],sig)
        for b in range(3):H[...,a,b]=G(H[...,a,b],sig)
    pr=np.array([3.0,1.,1.])/prior**2*.02*1.0;H+=np.eye(3,dtype=np.float32)*pr.astype(np.float32)
    g[...,1:]-=tilt*pr[1];g[...,0]-=da*pr[0];H=np.nan_to_num(H);g=np.nan_to_num(g);x=np.linalg.solve(H+1e-5*np.eye(3,dtype=np.float32),g[...,None])[...,0];tilt+=np.clip(x[...,1:],-.25,.25);da+=np.clip(x[...,0],-.2,.2);tilt=np.clip(tilt,-.9,.9)
    if it in(0,9):print(it,'lum rms',np.sqrt((R2/(Wt+1e-6))[facem&(cov>1)]).mean(),'tilt deg mean',np.degrees(np.arctan(np.linalg.norm(tilt,axis=2)))[facem&(cov>1)].mean())
NN=N+tilt[...,:1]*t1+tilt[...,1:]*t2;NN/=np.linalg.norm(NN,axis=2,keepdims=True)+1e-9;conf=np.clip(cov/1.2,0,1)
np.savez(W2+'ps.npz',N=N.astype(np.float32),NN=NN.astype(np.float32),T=T_,da=da,conf=conf,cov=cov,**{'sh_'+k:sh[k] for k in ks})
# ---- push the mesh towards those normals
def integrate(V,NN,conf,lamp=.012,passes=3):
    V=V.copy();fc=T;c1=np.array([[vt[TT[:,j],0]*S,(1-vt[TT[:,j],1])*S] for j in range(3)]).mean(0);cx=np.clip(c1[0],0,S-1).astype(int);cy=np.clip(c1[1],0,S-1).astype(int)
    sel=raw[fc][:,:,2].min(1)>1.0;tn=NN[cy,cx];cf=conf[cy,cx]*(sel);n0=np.cross(V[fc[:,1]]-V[fc[:,0]],V[fc[:,2]]-V[fc[:,0]]);ar=np.linalg.norm(n0,axis=1);nf0=n0/(ar[:,None]+1e-12)
    nmap=N[cy,cx];rot=tn-nmap;tn=nf0+rot*cf[:,None];tn/=np.linalg.norm(tn,axis=1,keepdims=True)     # apply only the *change* in normal
    vn=vnorm(V[:NV],T);rows=[];v_=[];col=[];rhs=[];ne=0
    for a,b in((0,1),(1,2),(2,0)):
        i,j=fc[:,a],fc[:,b];e=V[j]-V[i];L_=np.linalg.norm(e,axis=1)+1e-6;wt=1/np.sqrt(L_);A1=(tn*vn[j]).sum(1)*wt;A0=-(tn*vn[i]).sum(1)*wt;r=-(tn*e).sum(1)*wt;m=len(fc);rows+=[np.arange(m)+ne,np.arange(m)+ne];col+=[j,i];v_+=[A1,A0];rhs.append(r);ne+=m
    A=sp.csr_matrix((np.concatenate(v_),(np.concatenate(rows),np.concatenate(col))),shape=(ne,NV));b=np.concatenate(rhs);fixw=np.where((raw[:NV,2]<1.2)|(raw[:NV,1]<-9.8),1e3,lamp);x=spl.spsolve((A.T@A+sp.diags(fixw)+2e-3*(Lp.T@Lp)).tocsc(),A.T@b);x=np.clip(x,-.35,.35);V[:NV]+=vn*x[:,None];print('displacement mm mean',10*np.abs(x[:6706]).mean(),'max',10*np.abs(x[:6706]).max());return V
if __name__=='__main__':
    V2=integrate(V,NN,conf);save(V2,_a[3] if len(_a)>3 else 'ps1.npz')
    def tov(A):a=A.copy();a[~(facem)]=0;return a
    al=(np.exp(T_+0)*((np.array([128,160,208])/255)**2.2)).clip(0,1)**(1/2.2)*255
    cv2.imwrite(W2+'ps.jpg',np.hstack([cv2.resize(x_.astype(np.uint8),(620,620),interpolation=cv2.INTER_AREA) for x_ in(al,(N*127+128),(NN*127+128))]))

"""Step 2. Solve the head shape from all photos together.
  python 2_shape.py [--stiff 0.02] [--sym 900] [--rim 1.6] [--out head]
Stage 1 lines up the face points (cameras, expression, rough shape). Stage 2 makes the actual skin pixels of all photos agree and pulls in the face outline.
--stiff is the setting that matters most: higher is safer and blander, lower follows the photos more and goes lumpy. Try 0.04, 0.02 and 0.01 and look.
--sym pulls the CHANGES towards symmetry, only lightly. --points-only stops after stage 1.
Writes FACEWORK/<out>.npz. Look at it with 3_look.py before believing it."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')                       # the photos run side by side instead
import argparse,time,copy
from multiprocessing.pool import ThreadPool
from kit import *
from facemap import facemap
import scipy.sparse as sp,scipy.sparse.linalg as spl
from scipy.spatial import cKDTree
ap=argparse.ArgumentParser();ap.add_argument('--stiff',type=float,default=.02);ap.add_argument('--sym',type=float,default=900);ap.add_argument('--rim',type=float,default=1.6);ap.add_argument('--out',default='head');ap.add_argument('--points-only',action='store_true');A_=ap.parse_args()
J_=photos();Lm=dict(np.load(W+'lms.npz'));order=[k for k in Lm if J_[k]['weight']>0 and not J_[k]['hold_out']];pq=np.array([J_[k]['weight'] for k in order]);pq=dict(zip(order,pq/pq.mean()));img={k:cv2.imread(W+f'ph/{k}.png') for k in order};size={k:np.array(img[k].shape[1::-1]) for k in order};pool=ThreadPool(os.cpu_count());pm=lambda f:pool.map(f,order)
assert len(order)>=3,'needs at least 3 usable photos, and 8 or more is much better'
c=facemap();gi=np.where(c['w']>0)[0];LI=c['vi'][gi];LW=c['bw'][gi];at=lambda X:np.einsum('jk,...jkc->...jc',LW,X[...,LI,:])
def skew(R_):
    J=np.zeros((len(R_),3,3));J[:,0,1]=R_[:,2];J[:,0,2]=-R_[:,1];J[:,1,0]=-R_[:,2];J[:,1,2]=R_[:,0];J[:,2,0]=R_[:,1];J[:,2,1]=-R_[:,0];return J
def Jp(f,P):
    J=np.zeros((len(P),2,3));J[:,0,0]=f/P[:,2];J[:,0,2]=-f*P[:,0]/P[:,2]**2;J[:,1,1]=f/P[:,2];J[:,1,2]=-f*P[:,1]/P[:,2]**2;return J
# ---------------------------------------------------------------- stage 1: face points
n0,I0,E0=at(raw),at(Id),at(E);w0=c['w'][gi];ln=at(vnorm(raw));look=np.array([e.startswith('eyeLook') for e in ex]);cam={}
for k in order:
    s=np.ptp(Lm[k][:468],0).max();fo=J_[k]['focal'] or .72;f=fo*max(size[k]);u=Lm[k][152]-Lm[k][10];r=np.arctan2(-u[0],u[1]);m=(Lm[k][:468].mean(0)-size[k]/2)*15/s
    cam[k]=dict(R=Ro.from_rotvec([0,0,r]).as_matrix()@FL,t=np.array([m[0],m[1],f*15/s]),lf=np.log(f),f0=np.log(f),tight=20. if J_[k]['focal'] else 1.,e=np.zeros(len(ex)))
def pstep(k,X0):
    C=cam[k];RX=(X0+np.tensordot(C['e'],E0,1))@C['R'].T;P=RX+C['t'];f=np.exp(C['lf']);s=np.ptp(Lm[k][:468],0).max()*.006;q=f*P[:,:2]/P[:,2:];r=(q+size[k]/2-Lm[k][gi])/s
    vis=np.clip(-((ln@C['R'].T)*P).sum(1)/np.linalg.norm(P,axis=1)*2+.35,.04,1);return RX,q/s,Jp(f,P)/s,r,w0*vis/(1+(np.linalg.norm(r,axis=1)/3)**2)
def pose(k,X0,its,expr):
    C=cam[k];ne=len(ex);reg=np.r_[np.full(6,1e-6),4/.15**2*C['tight'],np.where(look,1e8,1/.25**2) if expr else np.full(ne,1e9)]
    for _ in range(its):
        RX,q,J,r,w=pstep(k,X0);G=np.concatenate([J@skew(RX),J,q[...,None],np.einsum('mij,emj->mie',J@C['R'],E0)],2);G=(G*np.sqrt(w)[:,None,None]).reshape(-1,7+ne);x0=np.r_[np.zeros(6),C['lf']-C['f0'],C['e']];M=G.T@G;b=-G.T@(r*np.sqrt(w)[:,None]).ravel()-reg*x0;fix=np.zeros(7+ne,bool)
        for _ in range(8):                                               # expressions cannot go below zero
            fr=~fix;dx=np.zeros(7+ne);dx[fix]=-x0[fix];dx[fr]=np.linalg.solve(M[np.ix_(fr,fr)]+np.diag(reg[fr]),b[fr]-M[np.ix_(fr,fix)]@dx[fix]);bad=fr&(np.r_[np.ones(7),x0[7:]+dx[7:]]<-1e-6)
            if not bad.any():break
            fix|=bad
        C['R']=Ro.from_rotvec(dx[:3]).as_matrix()@C['R'];C['t']=C['t']+dx[3:6];C['lf']+=np.clip(dx[6],-.2,.2);C['e']=np.clip(C['e']+dx[7:],0,1.1)
def err(k,X0):r,w=pstep(k,X0)[3:];v=float(np.sqrt((w*(r**2).sum(1)).sum()/w.sum()))*.6;return v if np.isfinite(v) and cam[k]['t'][2]>10 else 99.
def lock(k):
    c0=copy.deepcopy(cam[k])
    try:pose(k,n0,15,False);v=err(k,n0)
    except np.linalg.LinAlgError:v=99.
    if v<2.5:return
    best=(v,copy.deepcopy(cam[k]))                                       # did not settle: restart from several head turns
    for yw in(0,-25,25,-45,45):
        for pt in(0,20,-20):
            cam[k]=copy.deepcopy(c0);cam[k]['R']=c0['R']@Ro.from_euler('YX',[yw,pt],degrees=True).as_matrix()
            try:pose(k,n0,12,False);v=err(k,n0)
            except np.linalg.LinAlgError:continue
            if v<best[0]:best=(v,copy.deepcopy(cam[k]))
    cam[k]=best[1];print('  restarted',k,'%.1f'%best[0])
t0=time.time();pm(lock);a=np.zeros(len(Id));D=np.zeros_like(n0);X0=n0
for _ in range(12):
    pm(lambda k:pose(k,X0,3,True))
    def idk(k):RX,q,J,r,w=pstep(k,X0);w=np.sqrt(w*pq[k]);G=(np.einsum('mij,emj->mie',J@cam[k]['R'],I0)*w[:,None,None]).reshape(-1,len(Id));return G.T@G,G.T@(r*w[:,None]).ravel()
    o=pm(idk);rg=len(order)*1.2;a=a-np.linalg.solve(sum(q[0] for q in o)+rg*np.eye(len(a)),sum(q[1] for q in o)+rg*a);X0=n0+np.tensordot(a,I0,1)
kr=lambda a_,b_:np.exp(-((a_[:,None]-b_[None])**2).sum(2)/(2*1.6**2));KK=kr(n0,n0)+1e-3*np.eye(len(n0));Ki=np.kron(np.linalg.inv(KK),np.eye(3))*40;ix=np.arange(len(n0))
for _ in range(6):
    M=Ki.copy();b=Ki@D.ravel()
    for k in order:
        RX,q,J,r,w=pstep(k,X0+D);G=J@cam[k]['R'];w=w*pq[k];Q=np.einsum('m,mij,mik->mjk',w,G,G);g=np.einsum('m,mij,mi->mj',w,G,r);b+=g.ravel()
        for i in range(3):
            for j in range(3):M[ix*3+i,ix*3+j]+=Q[:,i,j]
    D=D-np.linalg.solve(M,b).reshape(-1,3);pm(lambda k:pose(k,X0+D,3,True))
w=np.linalg.solve(KK,D);V=raw+np.tensordot(a,Id,1);V=V+np.concatenate([kr(raw[i:i+4000],n0)@w for i in range(0,len(raw),4000)]);er={k:err(k,X0+D) for k in order}
print('face points lined up in %.0fs. Error as %% of face size:'%(time.time()-t0),{k[-10:]:round(v,1) for k,v in er.items()})
bad=[k for k in order if er[k]>2.5]
if bad:print('  CHECK these did not line up; look at them, fix or drop:',bad)
save_head(W+A_.out+'_points.npz',V,cam,size)
if A_.points_only:sys.exit()
# ---------------------------------------------------------------- stage 2: every visible skin pixel, plus the outline
SKIN=[1,10,11,12,13,2,3];EX=np.where(~look)[0];Eh=E[EX];ne=len(EX);TS=900;_,uid,ubc=rast(np.c_[vt[:,0]*TS,(1-vt[:,1])*TS,np.ones(len(vt))],TT,TS,TS);tx=uid>=0;tri=T[uid[tx]];B=ubc[tx].astype(float);yx=np.argwhere(tx);Pr=(raw[tri]*B[...,None]).sum(1);keep=(Pr[:,2]>2.2)&(Pr[:,1]>-9.2)&(Pr[:,1]<11)&(yx.sum(1)%2==0);tri=tri[keep];B=B[keep]
LP=n0;eyeish=(np.abs(LP[:,1]-3.5)<2.2)&(np.abs(LP[:,0])>1.2);rimp=(np.abs(LP[:,0])>5.6)|(LP[:,1]<-7);lw=np.where(LP[:,1]>5.2,.05,np.where(eyeish,.35,np.where(rimp,.15,1.)))*np.clip(w0,.1,1);lw=np.where((np.abs(LP[:,0])<3.6)&(LP[:,1]<-1.2)&(LP[:,1]>-6.2),lw*2.5,lw)
ed=np.vstack([T[:,[0,1]],T[:,[1,2]],T[:,[2,0]]]);ed=np.vstack([ed,ed[:,::-1]]);A=sp.csr_matrix((np.ones(len(ed)),(ed[:,0],ed[:,1])),shape=(NV,NV));A.data[:]=1;dg=np.asarray(A.sum(1)).ravel();dg[dg==0]=1;Lp=sp.eye(NV)-sp.diags(1/dg)@A;Lx=sp.kron(Lp,sp.eye(3)).tocsr();LL=Lx.T@Lx
yv,zv=raw[:NV,1],raw[:NV,2];stiff=np.where((zv>1.2)&(yv>-9.8)&(yv<10.5),300.,1e6);nol=(np.linalg.norm(raw[:NV,None]-raw[lm68[48:68]][None],axis=2).min(1)>1)&(np.linalg.norm(raw[:NV,None]-raw[lm68[36:48]][None],axis=2).min(1)>.9);mir=cKDTree(raw[:NV]).query(raw[:NV]*[-1,1,1])[1];n3=np.arange(NV)
Sy=sp.vstack([sp.csr_matrix((np.r_[np.ones(NV),-np.full(NV,s)],(np.r_[n3,n3],np.r_[n3*3+q,mir*3+q])),shape=(NV,3*NV)) for q,s in((0,-1.),(1,1.),(2,1.))]).tocsr();SS=Sy.T@Sy
class O:pass
def prep(k):
    o=O();lab=np.load(W+f'ph/lab_{k}.npy');im=img[k];sc=min(1.5,640/np.ptp(Lm[k],0).max())
    if sc<1:im=cv2.GaussianBlur(im,(0,0),.45/sc)
    im=cv2.resize(im,None,fx=sc,fy=sc,interpolation=cv2.INTER_AREA if sc<1 else cv2.INTER_CUBIC);lab=cv2.resize(lab,im.shape[1::-1],interpolation=cv2.INTER_NEAREST);p=Lm[k]*sc;m0=np.maximum(p.min(0)-160,0).astype(int);m1=(p.max(0)+160).astype(int);im=im[m0[1]:m1[1],m0[0]:m1[0]];lab=lab[m0[1]:m1[1],m0[0]:m1[0]]
    near=cv2.dilate(np.isin(lab,[17,6,18]).astype(np.uint8),np.ones((9,9),np.uint8))>0                 # stay clear of hair, glasses and hats
    o.skin=np.isin(lab,SKIN).astype(np.float32);o.mask=cv2.erode((np.isin(lab,SKIN)&~near).astype(np.uint8),np.ones((5,5),np.uint8)).astype(np.float32);o.lum=np.log((im.astype(np.float32).mean(2)+6)/255);o.sc=sc;o.c=size[k]*sc/2-m0;o.lm=Lm[k][gi]*sc-m0
    fm=cv2.GaussianBlur(np.isin(lab,SKIN+[4,5]).astype(np.uint8)*255,(0,0),2);e=(cv2.morphologyEx((fm>127).astype(np.uint8),cv2.MORPH_GRADIENT,np.ones((3,3),np.uint8))>0)&(cv2.dilate(np.isin(lab,[0,14,16]).astype(np.uint8),np.ones((5,5),np.uint8))>0);o.edge=np.argwhere(e)[:,::-1].astype(float);o.tree=cKDTree(o.edge) if len(o.edge)>=20 else None;return o
PH=dict(zip(order,pm(prep)))
def proj2(k,X):C=cam[k];o=PH[k];RX=X@C['R'].T;P=RX+C['t'];return RX,P,np.exp(C['lf'])*o.sc*P[:,:2]/P[:,2:]+o.c
def seen(k,V,sig,big):
    o=PH[k];C=cam[k];X=V[:NV]+np.tensordot(C['e'][EX],Eh[:,:NV],1);RX,P,p=proj2(k,X);H,Wd=o.mask.shape;z,_,_=rast(np.c_[p,P[:,2]],T,Wd,H);RS,PS,ps=proj2(k,(X[tri]*B[...,None]).sum(1));n=vnorm(X);nS=(n[tri]*B[...,None]).sum(1);nS/=np.linalg.norm(nS,axis=1,keepdims=True)+1e-9;cv=-((nS@C['R'].T)*PS).sum(1)/np.linalg.norm(PS,axis=1);zz=z[np.clip(ps[:,1].astype(int),0,H-1),np.clip(ps[:,0].astype(int),0,Wd-1)];w=np.clip((cv-.22)/.5,0,1)*(PS[:,2]<zz+.12)*smp(o.mask,ps)*pq[k]
    b=lambda a_,s:cv2.GaussianBlur(a_,(0,0),s);h=((b(o.lum*o.skin,sig)/(b(o.skin,sig)+1e-3)-b(o.lum*o.skin,big)/(b(o.skin,big)+1e-3))*o.skin).astype(np.float32);return dict(P=P,p=p,n=n,X=X,RS=RS,PS=PS,w=w,h=smp(h,ps),g=np.stack([smp(cv2.Sobel(h,cv2.CV_32F,1,0,ksize=3)/8,ps),smp(cv2.Sobel(h,cv2.CV_32F,0,1,ksize=3)/8,ps)],1))
def agree(D):
    H=np.array([D[k]['h'] for k in order]);w_=np.array([D[k]['w'] for k in order]);m=(H*w_).sum(0)/(w_.sum(0)+1e-6)
    for _ in range(4):w=w_/(1+((H-m)/.05)**2);m=(H*w).sum(0)/(w.sum(0)+1e-6)
    return m,w_.sum(0)
def pix(dd,m,cov,step):
    w=dd['w'];ok=np.where((w>.02)&(cov>w*1.4))[0][::step];g=np.clip((m[ok]*dd['h'][ok]*w[ok]).sum()/((m[ok]**2*w[ok]).sum()+1e-6),.6,1.6);r=dd['h'][ok]-g*m[ok];return ok,r,w[ok]/(1+(r/.06)**2)
def rim(k,dd,maxd):
    o=PH[k]
    if o.tree is None:return None
    n=dd['n']@cam[k]['R'].T;cv=-(n*dd['P']).sum(1)/np.linalg.norm(dd['P'],axis=1);q=np.where((np.abs(cv)<.16)&(zv>1.5)&(yv<6)&(yv>-9)&((np.abs(raw[:NV,0])>1.5)|(yv<-5.5))&nol)[0]
    if len(q)<5:return None
    ds,j=o.tree.query(dd['p'][q]);nn=n[q][:,:2];nn=nn/(np.linalg.norm(nn,axis=1,keepdims=True)+1e-9);r=((dd['p'][q]-o.edge[j])*nn).sum(1);ok=(ds<maxd)&(np.abs(r)>ds*.55);return q[ok],nn[ok],r[ok]
def pts(k,dd):RL,PL,pl=proj2(k,(dd['X'][LI]*LW[...,None]).sum(1));rl=pl-PH[k].lm;cv=-(((dd['n'][LI]*LW[...,None]).sum(1)@cam[k]['R'].T)*PL).sum(1)/np.linalg.norm(PL,axis=1);return RL,PL,rl,cv
El=np.einsum('mnij,ni->nmj',Eh[:,LI],LW);Vref=V[:NV].copy();s0=A_.stiff
for it,(sig,big,lam,wp,wl) in enumerate([(5,40,s0*6e7,150,.4)]*4+[(3.5,30,s0*2.5e7,220,.3)]*3+[(2.4,24,s0*1e7,300,.2)]*2):
    t1=time.time();DD=dict(zip(order,pm(lambda k:seen(k,V,sig,big))));m,cov=agree(DD);md=40 if it<4 else 22
    def recam(k):
        dd=DD[k];C=cam[k];f=np.exp(C['lf'])*PH[k].sc;ok,r,ww=pix(dd,m,cov,4);H=np.diag(np.r_[np.full(6,1e-3),np.full(ne,2500.)]);g=np.r_[np.zeros(6),625*C['e'][EX]];rms=np.nan
        if len(ok)>50:
            rms=np.sqrt(np.average(r**2,weights=dd['w'][ok]));G=np.einsum('ni,nij->nj',dd['g'][ok],Jp(f,dd['PS'][ok]));GR=G@C['R'];Je=sum(np.einsum('mnj,nj->nm',Eh[:,tri[ok][:,q]],GR*B[ok][:,q,None]) for q in range(3));J=np.c_[np.einsum('ni,nij->nj',G,skew(dd['RS'][ok])),G,Je];ww=ww*wp;H+=(J*ww[:,None]).T@J;g+=(J*ww[:,None]).T@r
        RL,PL,rl,cv=pts(k,dd);JL=Jp(f,PL);J=np.concatenate([JL@skew(RL),JL,np.einsum('nij,jl,nml->nim',JL,C['R'],El)],2).reshape(-1,6+ne);w=np.repeat(lw*np.clip((cv+.05)/.35,.02,1)/(1+(np.linalg.norm(rl,axis=1)/6)**2)*wl,2);H+=(J*w[:,None]).T@J;g+=(J*w[:,None]).T@rl.ravel();q=rim(k,dd,md)
        if q is not None:cd,nn,rr=q;Jq=np.einsum('ni,nij->nj',nn,Jp(f,dd['P'][cd]));J=np.c_[np.einsum('ni,nij->nj',Jq,skew(dd['P'][cd]-C['t'])),Jq,np.einsum('nj,mnj->nm',Jq@C['R'],Eh[:,cd])];w=A_.rim*.5/(1+(rr/8)**2);H+=(J*w[:,None]).T@J;g+=(J*w[:,None]).T@rr
        x=-np.linalg.solve(H,g);C['R']=Ro.from_rotvec(np.clip(x[:3],-.05,.05)).as_matrix()@C['R'];C['t']=C['t']+np.clip(x[3:6],-1,1);C['e'][EX]=np.clip(C['e'][EX]+np.clip(x[6:],-.2,.2),-.3,1.1);return rms
    rms=np.nanmean(pm(recam));DD=dict(zip(order,pm(lambda k:seen(k,V,sig,big))));m,cov=agree(DD)
    def eq(k):
        dd=DD[k];f=np.exp(cam[k]['lf'])*PH[k].sc;ok,r,ww=pix(dd,m,cov,1);R=cam[k]['R'];w=np.sqrt(ww*wp);G=np.einsum('ni,nij->nj',dd['g'][ok],Jp(f,dd['PS'][ok]))@R;n_=len(ok);J=sp.csr_matrix(((B[ok][:,:,None]*G[:,None]*w[:,None,None]).ravel(),(np.repeat(np.arange(n_),9),(tri[ok][:,:,None]*3+np.arange(3)).ravel())),shape=(n_,3*NV));H=J.T@J;g=J.T@(r*w)
        RL,PL,rl,cv=pts(k,dd);w=np.sqrt(lw*np.clip((cv-.1)/.4,0,1)/(1+(np.linalg.norm(rl,axis=1)/6)**2)*wl*pq[k]);JL=(Jp(f,PL)@R)*w[:,None,None];n_=len(gi);J=sp.csr_matrix(((LW[:,None,:,None]*JL[:,:,None,:]).ravel(),(np.repeat(np.arange(2*n_),9),np.repeat((LI[:,:,None]*3+np.arange(3)).reshape(n_,1,9),2,1).ravel())),shape=(2*n_,3*NV));H=H+J.T@J;g+=J.T@(rl*w[:,None]).ravel();q=rim(k,dd,md)
        if q is not None:cd,nn,rr=q;Jq=np.einsum('ni,nij->nj',nn,Jp(f,dd['P'][cd])@R);w=np.sqrt(A_.rim*pq[k]/(1+(rr/8)**2));J=sp.csr_matrix(((Jq*w[:,None]).ravel(),(np.repeat(np.arange(len(cd)),3),(cd[:,None]*3+np.arange(3)).ravel())),shape=(len(cd),3*NV));H=H+J.T@J;g+=J.T@(rr*w)
        return H,g
    o=pm(eq);Reg=lam*LL+sp.diags(np.repeat(stiff,3))+A_.sym*SS;gg=sum(q[1] for q in o)+Reg@(V[:NV]-Vref).ravel();x=spl.spsolve((sum(q[0] for q in o)+Reg+1e-6*sp.eye(3*NV)).tocsc(),-gg).reshape(-1,3);V=V.copy();V[:NV]+=np.clip(x,-.25,.25);mv=np.linalg.norm(V[:NV]-Vref,axis=1)[zv>1.2]*10
    print('pass %d  photo mismatch %.4f (detail level %s)  moved mean %.1f mm, most %.1f mm  %.0fs'%(it+1,rms,sig,mv.mean(),mv.max(),time.time()-t1),flush=True)
save_head(W+A_.out+'.npz',V,cam,size);print('saved',W+A_.out+'.npz')

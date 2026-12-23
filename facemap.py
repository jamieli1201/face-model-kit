"""Which point of the base head each of the 478 MediaPipe face points sits on. Built once from grey renders of the base head, then cached in the kit folder."""
from kit import *
def facemap():
    f=KIT+'corr.npz'
    if os.path.exists(f):return dict(np.load(f))
    from likeness import marks
    from scipy.spatial import cKDTree
    N=raw;t=[];m=[]
    for q,k in zip(F[mat<8],mat[mat<8]):
        t.append(q[:3]);m.append(k)
        if q[3]>=0:t.append(q[[0,2,3]]);m.append(k)
    t=np.array(t,np.int32);m=np.array(m);C=np.array([[140,165,215],[140,165,215],[80,80,150],[225,235,235],[235,235,235],[40,45,60],[235,235,235],[40,45,60]],float);vn=vnorm(N,t);S=900;H=[[] for _ in range(478)]
    for yaw in(-40,-25,-12,0,12,25,40):
        for pit in(-12,0,12):
            cam,sz=view(yaw,pit,S,90,25,(0,-1,2));p=project(N,cam,sz);_,i,b=rast(p,t,S,S);ok=i>=0;im=np.full((S,S,3),90.);n=(vn[t[i[ok]]]*b[ok][...,None]).sum(1)@cam['R'].T;n/=np.linalg.norm(n,axis=1)[:,None]+1e-9;X=(N[t[i[ok]]]*b[ok][...,None]).sum(1);c=C[m[i[ok]]].copy()
            for ids in(lm68[22:27],lm68[17:22]):    # painted brows and lips help the detector
                q=N[ids];dd=np.min(np.linalg.norm(X[:,None,:2]-np.array([q[a]*(1-w)+q[a+1]*w for a in range(4) for w in(0,.33,.66)])[None,:,:2],axis=2),1);c[(dd<.42)&(X[:,2]>4)]=[50,60,80]
            lp=cv2.convexHull(N[lm68[48:60]][:,:2].astype(np.float32))[:,0];c[np.array([cv2.pointPolygonTest(lp,(float(a),float(e)),False)>0 for a,e in X[:,:2]])&(X[:,2]>6)&(m[i[ok]]==0)]=[110,110,195]
            im[ok]=(c*(np.clip(n@np.array([.3,-.45,-.84]),0,1)*.75+.28)[:,None]).clip(0,255);q=marks(cv2.GaussianBlur(im.astype(np.uint8),(3,3),0))
            if q is None:continue
            nz=np.zeros((S,S));nz[ok]=-n[:,2]
            for j,(x,y) in enumerate(q.astype(int)):
                if 0<=x<S and 0<=y<S and i[y,x]>=0 and m[i[y,x]]==0 and nz[y,x]>.25:H[j].append((nz[y,x]**2,(N[t[i[y,x]]]*b[y,x][:,None]).sum(0)))
    P=np.zeros((478,3));sd=np.full(478,9.)
    for j,h in enumerate(H):
        if h:
            w=np.array([a for a,_ in h]);q=np.array([a for _,a in h]);w=w*np.exp(-((q-np.median(q,0))**2).sum(1)/.5)+1e-9;P[j]=(w[:,None]*q).sum(0)/w.sum();sd[j]=np.sqrt((w*((q-P[j])**2).sum(1)).sum()/w.sum())+.4/len(h)
    tf=t[m==0];kt=cKDTree(N[tf].mean(1));vi=np.zeros((478,3),int);bw=np.zeros((478,3))
    for j in range(478):
        best=99
        for i in kt.query(P[j],24)[1]:
            a,b_,c=N[tf[i]];uv=np.linalg.lstsq(np.stack([b_-a,c-a],1),P[j]-a,rcond=None)[0];w=np.clip([1-uv.sum(),*uv],0,1);w/=w.sum();dd=np.linalg.norm(w@N[tf[i]]-P[j])
            if dd<best:best=dd;vi[j]=tf[i];bw[j]=w
    wt=1/(sd**2+.12**2);wt=np.clip(wt/np.median(wt),.05,2);wt[sd>2]=0;wt[[191,80,81,82,312,311,310,415,95,88,87,317,318,324]]=0;wt[468:]=0
    for a,q in {78:60,81:61,13:62,311:63,308:64,402:65,14:66,178:67,33:36,160:37,158:38,133:39,153:40,144:41,362:42,385:43,387:44,263:45,373:46,380:47}.items():vi[a]=lm68[q];bw[a]=[1,0,0];wt[a]=2
    np.savez(f,vi=vi,bw=bw,w=wt);return dict(vi=vi,bw=bw,w=wt)

"""Shared code: base head, rasteriser, cameras, grey renders. Set FACEKIT to the setup.sh folder and FACEWORK to this person's folder."""
import os,sys,json,ctypes
import numpy as np,cv2
from scipy.spatial.transform import Rotation as Ro
KIT=os.path.expanduser(os.environ.get('FACEKIT','~/facekit'))+'/';W=os.path.expanduser(os.environ.get('FACEWORK','./work'))+'/'
os.makedirs(W,exist_ok=True)
def _ict():
    f=KIT+'ict.npz'
    if not os.path.exists(f):
        D=KIT+'ict/FaceXModel/';vs=lambda p:np.array([l.split()[1:4] for l in open(p) if l.startswith('v ')],np.float32)
        N=vs(D+'generic_neutral_mesh.obj');J=json.load(open(D+'vertex_indices.json'));ex=J['expressions'];F=[];FT=[];mat=[];uv=[];ms=[]
        for l in open(D+'generic_neutral_mesh.obj'):
            if l.startswith('vt '):uv.append([float(a) for a in l.split()[1:3]])
            elif l.startswith('usemtl'):
                m=l.split()[1]
                if m not in ms:ms.append(m)
            elif l.startswith('f '):
                t=[a.split('/') for a in l.split()[1:]];p=[-1]*(4-len(t));F.append([int(a[0])-1 for a in t]+p);FT.append([int(a[1])-1 for a in t]+p);mat.append(ms.index(m))
        np.savez(f,N=N,I=np.stack([vs(D+'identity%03d.obj'%i)-N for i in range(100)]),E=np.stack([vs(D+e+'.obj')-N for e in ex]),uv=np.array(uv,np.float32),F=np.array(F),FT=np.array(FT),mat=np.array(mat),mats=np.array(ms),ex=np.array(ex),lm68=np.array(J['idx_to_landmark_verts']))
    return np.load(f)
d=_ict();raw=d['N'].astype(float);Id=d['I'].astype(float);E=d['E'].astype(float);ex=[str(e) for e in d['ex']];F=d['F'];FT=d['FT'];mat=d['mat'];vt=d['uv'].astype(float);lm68=d['lm68']
def tris(ms):
    s=np.isin(mat,ms);f,t=F[s],FT[s];q=f[:,3]>=0
    return np.concatenate([f[:,:3],f[q][:,[0,2,3]]]).astype(np.int32),np.concatenate([t[:,:3],t[q][:,[0,2,3]]]).astype(np.int32)
T,TT=tris([0,1]);NV=int(T.max())+1            # skin of face, head and neck
TA,_=tris(list(range(8)))                       # with eyes and mouth
_l=ctypes.CDLL(KIT+'rast.so')
def rast(v,t,Wd,H):
    """v: x,y in pixels and depth. Returns depth map, triangle id (-1 = empty), barycentrics."""
    v=np.ascontiguousarray(np.c_[v[:,:2],1/v[:,2]],np.float64);t=np.ascontiguousarray(t,np.int32);i=np.empty((H,Wd),np.int32);b=np.zeros((H,Wd,3),np.float32);z=np.empty((H,Wd),np.float32);p=lambda a:a.ctypes.data_as(ctypes.c_void_p);_l.rast(p(v),p(t),len(t),Wd,H,p(i),p(b),p(z))
    return np.where(i>=0,1/np.where(i>=0,z,1),1e9).astype(np.float32),i,b
def vnorm(X,T_=T):
    fn=np.cross(X[T_[:,1]]-X[T_[:,0]],X[T_[:,2]]-X[T_[:,0]]);v=np.zeros_like(X)
    for i in range(3):np.add.at(v,T_[:,i],fn)
    return v/(np.linalg.norm(v,axis=1)[:,None]+1e-12)
FL=np.diag([1.,-1,-1])                          # model (y up, z to the front) to camera (y down, z away)
def photos():return json.load(open(W+'photos.json'))
def save_head(f,V,cam,size):np.savez(f,V=V,order=list(cam),**{f'{k}_{n}':np.array(cam[k][n]) for k in cam for n in('R','t','lf','e')},**{k+'_size':size[k] for k in cam})
def load_head(f):
    z=np.load(f);o=[str(k) for k in z['order']];return z['V'],{k:dict(R=z[k+'_R'],t=z[k+'_t'],lf=float(z[k+'_lf']),e=z[k+'_e'].copy()) for k in o},{k:z[k+'_size'] for k in o}
def project(X,C,size):
    P=X@C['R'].T+C['t'];f=np.exp(C['lf']);return np.c_[f*P[:,0]/P[:,2]+size[0]/2,f*P[:,1]/P[:,2]+size[1]/2,P[:,2]]
def view(yaw=0,pit=0,S=600,dist=86.,span=27.,cen=(0,.6,3.)):
    R=FL@Ro.from_euler('YX',[yaw,pit],degrees=True).as_matrix();return dict(R=R,t=np.array([0,0,dist])-R@np.array(cen),lf=np.log(S*dist/span)),(S,S)
def rest(cam):
    """Resting expression: weighted average over photos marked rest in photos.json, left/right differences kept."""
    J=photos();ks=[k for k in cam if J.get(k,{}).get('rest')] or list(cam);w=np.array([max(J.get(k,{}).get('weight',1),.05) for k in ks]);e=sum(a*cam[k]['e'] for a,k in zip(w,ks))/w.sum()
    e[[i for i,n in enumerate(ex) if n.startswith('eyeLook')]]=0;return e
def resting(V,cam):
    """The head with its resting expression. If the calm photos have closed lips, the averaged expression is closed too."""
    e=rest(cam);J=photos();r=[J[k]['mouth_open'] for k in cam if J.get(k,{}).get('rest')];X=V+np.tensordot(e,E,1);gap=lambda X:float((X[lm68[[61,62,63]],1]-X[lm68[[67,66,65]],1]).mean())
    if r and np.median(r)<.02:
        j=ex.index('jawOpen');g0=gap(X);g1=gap(X-.1*E[j]);X=X+np.clip(.1*(g0-.02)/(g1-g0+1e-9),-.35,0)*E[j] if g0>.02 and g0>g1 else X
    return X
def grey(X,yaw=0,S=600,light=(.35,-.5,-.8)):
    C,sz=view(yaw,0,S);p=project(X,C,sz);_,i,b=rast(p,TA,S,S);n=vnorm(X,TA)@C['R'].T;ok=i>=0;im=np.full((S,S),70.);q=(n[TA[i[ok]]]*b[ok][...,None]).sum(1);q/=np.linalg.norm(q,axis=1)[:,None]+1e-9;l=np.array(light);l=l/np.linalg.norm(l)
    im[ok]=(235*(.18+.75*np.clip(q@l,0,1)+.12*np.clip(q@np.array([-.8,0,-.6]),0,1))**.9).clip(0,255);return cv2.cvtColor(im.astype(np.uint8),cv2.COLOR_GRAY2BGR)
def smp(A,p,fl=cv2.INTER_LINEAR,bv=0):return np.concatenate([cv2.remap(A,p[None,a:a+30000,0].astype(np.float32),p[None,a:a+30000,1].astype(np.float32),fl,borderValue=bv)[0] for a in range(0,len(p),30000)])
def label(im,t,h=26):
    o=cv2.copyMakeBorder(im,h,0,0,0,cv2.BORDER_CONSTANT,value=(255,255,255));cv2.putText(o,t,(6,int(h*.72)),0,.5,(20,20,20),1,cv2.LINE_AA);return o

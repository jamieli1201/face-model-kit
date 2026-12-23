"""Step 3. Look before going further. Writes pictures into FACEWORK.
  python 3_look.py lineup head_a [head_b ...]   grey heads side by side, neutral letters: show the person these and ask which one is them
  python 3_look.py overlay head_a               every photo beside the grey head from the same camera, with the head's outline drawn on the photo
  python 3_look.py wrap head_a [photo]          the photo's own skin on the solved shape, seen from other angles. Wrong here = the shape is wrong. Right here = any later trouble is skin, light, eyes or hair
  python 3_look.py sheet out.jpg a.png b.png    labelled comparison of any pictures (A, B, C ...)"""
from kit import *
def fit(im,S):
    h,w=im.shape[:2];s=S/max(h,w);im=cv2.resize(im,(round(w*s),round(h*s)),interpolation=cv2.INTER_AREA);o=np.full((S,S,3),255,np.uint8);y,x=(S-im.shape[0])//2,(S-im.shape[1])//2;o[y:y+im.shape[0],x:x+im.shape[1]]=im;return o
def grid(ts,n):
    while len(ts)%n:ts.append(ts[0]*0+255)
    return np.vstack([np.hstack(ts[i:i+n]) for i in range(0,len(ts),n)])
def out(f,im):cv2.imwrite(W+f if '/' not in f else f,im,[cv2.IMWRITE_JPEG_QUALITY,90]);print('look at',W+f if '/' not in f else f)
def crop(k,S=420):
    p=np.load(W+'lms.npz')[k];h=np.ptp(p,0).max()*.8;c=(p.min(0)+p.max(0))/2;return np.float32([[S/2/h,0,S/2-c[0]*S/2/h],[0,S/2/h,S/2-c[1]*S/2/h]]),S
def posed(V,C):return V+np.tensordot(C['e'],E,1)
def lineup(ns):
    rows=[]
    for i,n in enumerate(ns):
        V,cam,_=load_head(W+n+'.npz');X=resting(V,cam);rows+=[label(grey(X,y,460),f'{chr(65+i)}  {t}') for y,t in((0,'front'),(-35,'side 1'),(35,'side 2'),(80,'profile'))];print(chr(65+i),'=',n)
    out('look_lineup.jpg',grid(rows,4))
def overlay(n):
    V,cam,size=load_head(W+n+'.npz');J=photos();ts=[]
    for k in sorted(cam,key=lambda k:-J[k]['weight']):
        M,S=crop(k);im=cv2.imread(W+f'ph/{k}.png');a=cv2.warpAffine(im,M,(S,S),flags=cv2.INTER_AREA);X=posed(V,cam[k]);p=project(X,cam[k],size[k]);p[:,:2]=p[:,:2]@M[:,:2].T+M[:,2];_,i,b=rast(p,TA,S,S);ok=i>=0;nn=(vnorm(X,TA)[TA[i[ok]]]*b[ok][...,None]).sum(1)@cam[k]['R'].T;g=np.full((S,S,3),90,np.uint8);l=np.array([.35,-.5,-.8]);l/=np.linalg.norm(l);g[ok]=(235*(.2+.78*np.clip(nn@l,0,1))).clip(0,255)[:,None]
        _,i2,_=rast(p,T,S,S);e=cv2.morphologyEx((i2>=0).astype(np.uint8),cv2.MORPH_GRADIENT,np.ones((3,3),np.uint8))>0;o=a.copy();o[e]=(0,255,0)
        for ids in(lm68[27:36],lm68[36:42],lm68[42:48],lm68[48:60]):cv2.polylines(o,[p[ids,:2].astype(np.int32)],len(ids)!=9,(0,255,255),1,cv2.LINE_AA)
        ts.append(label(np.hstack([a,g,o])[:,::1],k[-20:]))
    out('look_overlay.jpg',grid(ts,2))
def wrap(n,k=None):
    V,cam,size=load_head(W+n+'.npz');J=photos();fr=sorted(cam,key=lambda k:-J[k]['weight']*(1-min(1,2*abs(J[k]['turn'])))*(1.3 if J[k]['rest'] else 1));k=k or fr[0];im=cv2.imread(W+f'ph/{k}.png');X=posed(V,cam[k]);p=project(X,cam[k],size[k]);H,Wd=im.shape[:2];z,_,_=rast(p,TA,Wd,H);P=X@cam[k]['R'].T+cam[k]['t'];nrm=vnorm(X,TA)
    def draw(C,sz,M=None):
        q=project(X,C,sz)
        if M is not None:q[:,:2]=q[:,:2]@M[:,:2].T+M[:,2];S=crop(k)[1]
        else:S=sz[0]
        _,i,b=rast(q,TA,S,S);ok=i>=0;t=TA[i[ok]];uv=(p[t]*b[ok][...,None]).sum(1);d=smp(z,uv,cv2.INTER_NEAREST,1e9);nn=(nrm[t]*b[ok][...,None]).sum(1)@cam[k]['R'].T;PP=(P[t]*b[ok][...,None]).sum(1);cv=-(nn*PP).sum(1)/np.linalg.norm(PP,axis=1)/(np.linalg.norm(nn,axis=1)+1e-9);see=((uv[:,2]<d+.4)&(cv>.12))[:,None];o=np.full((S,S,3),70,np.uint8);o[ok]=np.where(see,smp(im,uv[:,:2],cv2.INTER_LINEAR),110);return o
    ts=[label(cv2.warpAffine(im,crop(k)[0],(420,420),flags=cv2.INTER_AREA),'photo '+k[-14:])]+[label(draw(*view(y,0,420)),f'its skin on the shape, turned {y}') for y in(0,-25,25)]
    for k2 in [q for q in sorted(cam,key=lambda q:-J[q]['weight']) if q!=k and abs(J[q]['turn']-J[k]['turn'])>.12][:2]:
        M,S=crop(k2);ts+=[label(cv2.warpAffine(cv2.imread(W+f'ph/{k2}.png'),M,(S,S),flags=cv2.INTER_AREA),'real photo '+k2[-14:]),label(draw(cam[k2],size[k2],M),'first photo turned to match it')]
    out('look_wrap.jpg',grid(ts,4))
if __name__=='__main__':
    a=sys.argv[1:]
    if len(a)<2:sys.exit(__doc__)
    if a[0]=='lineup':lineup(a[1:])
    elif a[0]=='overlay':overlay(a[1])
    elif a[0]=='wrap':wrap(a[1],*a[2:3])
    elif a[0]=='sheet':out(a[1],grid([label(fit(cv2.imread(f),520),f'{chr(65+i)}') for i,f in enumerate(a[2:])],min(4,len(a)-2)));[print(chr(65+i),'=',f) for i,f in enumerate(a[2:])]

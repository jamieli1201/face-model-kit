"""Likeness checks against photos of the same person.
  score: python likeness.py score render1.png [render2.png ...]      uses the photos listed in FACEWORK/photos.json
         python likeness.py score --dir PHOTO_DIR render1.png ...    no photos.json needed
  swap : python likeness.py swap hero_photo.png hero_render.png      render must come from that photo's own camera: 5_scene.py --photo NAME
Compare renders of ONE person made with the same camera, light and hair. Never compare scores between people."""
import sys,os,glob,json,warnings;os.environ.setdefault('GLOG_minloglevel','3');os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','3');warnings.filterwarnings('ignore')
import cv2,numpy as np,onnxruntime as ort,mediapipe as mp
from PIL import Image,ImageOps
try:
    import pillow_heif;pillow_heif.register_heif_opener()
except ImportError:pass
KIT=os.path.expanduser(os.environ.get('FACEKIT','~/facekit'))+'/';W=os.path.expanduser(os.environ.get('FACEWORK','./work'))+'/'
so=ort.SessionOptions();so.log_severity_level=3
rec=ort.InferenceSession(KIT+'w600k_r50.onnx',so,providers=['CPUExecutionProvider'])
fm=mp.solutions.face_mesh.FaceMesh(static_image_mode=True,max_num_faces=6,refine_landmarks=True,min_detection_confidence=.2)
DST=np.array([[38.2946,51.6963],[73.5318,51.5014],[56.0252,71.7366],[41.5493,92.3655],[70.7299,92.2041]],np.float32)
def load(f):return cv2.cvtColor(np.array(ImageOps.exif_transpose(Image.open(f)).convert('RGB')),cv2.COLOR_RGB2BGR)
def faces(im,deep=True):
    """Every face found, as 478-point arrays, biggest first. deep also tries rotations and overlapping crops, for tilted or small faces."""
    h,w=im.shape[:2];s=min(h,w);boxes=[(0,0,w,h,a) for a in(0,-25,25,-50,50,90,-90)];out=[]
    for k in(.6,.4):
        z=int(s*k);boxes+=[(x,y,z,z,0) for y in range(0,h-z+1,max(1,z//2)) for x in range(0,w-z+1,max(1,z//2))]
    for x,y,bw,bh,a in boxes:
        M=cv2.getRotationMatrix2D((x+bw/2,y+bh/2),a,1);M[:,2]-=[x,y];r=fm.process(cv2.cvtColor(cv2.warpAffine(im,M,(bw,bh)),cv2.COLOR_BGR2RGB));I=cv2.invertAffineTransform(M)
        for f in r.multi_face_landmarks or []:
            p=np.array([[q.x*bw,q.y*bh] for q in f.landmark])@I[:,:2].T+I[:,2];c=p[:468].mean(0);sz=np.ptp(p[:468],0).max()
            if sz>40 and all(np.linalg.norm(c-q[:468].mean(0))>.4*sz for q in out):out.append(p)
        if out and not deep:break
        if out and (x,y,bw,bh)==(0,0,w,h) and a==0 and np.ptp(out[0],0).max()>.25*s:break
    return sorted(out,key=lambda p:-np.ptp(p,0).max())
def tighten(im,p):
    """Re-detect on upright crops and take the median: steadier points than one pass."""
    for _ in range(2):
        v=p[263]-p[33];an=np.arctan2(v[1],v[0]);c=(p.min(0)+p.max(0))/2;h=np.ptp(p,0).max()*.8;q=[]
        for ds,da in((1,0),(1.12,4),(.92,-4),(1.05,-2),(1,2)):
            a=an+np.radians(da);s=768/(2*h*ds);R=np.array([[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]])*s;M=np.c_[R,384-R@c];r=fm.process(cv2.cvtColor(cv2.warpAffine(im if s>.5 else cv2.GaussianBlur(im,(0,0),.45/s),M,(768,768),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE),cv2.COLOR_BGR2RGB));I=cv2.invertAffineTransform(M)
            for f in r.multi_face_landmarks or []:
                z=np.array([[u.x*768,u.y*768] for u in f.landmark])@I[:,:2].T+I[:,2]
                if np.linalg.norm(z.mean(0)-p.mean(0))<.3*h:q.append(z)
        if q:p=np.median(q,0)
    return p
def marks(im):
    f=faces(im);return f[0] if f else None
def emb(im,L):
    s=np.array([L[[33,133,159,145]].mean(0),L[[362,263,386,374]].mean(0),L[4],L[61],L[291]],np.float32)
    ms,md=s.mean(0),DST.mean(0);a,b=s-ms,DST-md;U,S,Vt=np.linalg.svd(b.T@a);D=np.diag([1,np.sign(np.linalg.det(U@Vt))]);R=U@D@Vt;c=(S*np.diag(D)).sum()/(a**2).sum()
    if c<.5:im=cv2.GaussianBlur(im,(0,0),.45/c)
    al=cv2.warpAffine(im,np.c_[c*R,md-c*R@ms],(112,112));e=0
    for i in(al,al[:,::-1]):e=e+rec.run(None,{rec.get_inputs()[0].name:((i[...,::-1].astype(np.float32)-127.5)/127.5).transpose(2,0,1)[None]})[0][0]
    return e/np.linalg.norm(e)
unit=lambda v:v/np.linalg.norm(v)
def photoset(d=None,skip=()):
    """name -> embedding. Uses the confirmed face points from 1_photos.py when there are any, so a group photo cannot score the wrong person."""
    if d is None:
        L=np.load(W+'lms.npz');J=json.load(open(W+'photos.json'));return {k:emb(cv2.imread(W+f'ph/{k}.png'),L[k]) for k in L if J[k]['weight']>0 and k not in skip}
    o={}
    for f in sorted(glob.glob(d+'/*')):
        if f.lower().rsplit('.',1)[-1] in('png','jpg','jpeg','heic','webp'):
            im=load(f);L=marks(im)
            if L is None:print('no face found, skipped:',os.path.basename(f));continue
            o[os.path.basename(f)]=emb(im,L)
    return o
def ceiling(o):
    A=np.array(list(o.values()));return {k:float(A[i]@unit(np.delete(A,i,0).sum(0))) for i,k in enumerate(o)}
def score(d,rs):
    o=photoset(d);c=ceiling(o);v=sorted(c.values());print('real photos against each other: lowest %.2f, middle %.2f, highest %.2f'%(v[0],np.median(v),v[-1]))
    if v[0]<.3:print('  CHECK, may be the wrong person:',[k for k in c if c[k]<.3])
    J=json.load(open(W+'photos.json')) if d is None else {};held=[k for k in o if J.get(k,{}).get('hold_out')];m=unit(np.sum(list(o.values()),0));mh=unit(np.sum([o[k] for k in held],0)) if held else None
    for f in rs:
        im=load(f);L=marks(im)
        if L is None:print('  no face found ',f);continue
        e=emb(im,L);print('  %.3f all photos%s   %s'%(e@m,'   %.3f held-out photos'%(e@mh) if held else '',f))
def swap(hp,hr):
    a,r=load(hp),load(hr);assert abs(a.shape[0]/a.shape[1]-r.shape[0]/r.shape[1])<.01,'photo and render must have the same framing: render with 5_scene.py --photo NAME';a=cv2.resize(a,r.shape[1::-1],interpolation=cv2.INTER_AREA)
    P,Q=marks(a),marks(r);assert P is not None and Q is not None,'no face found in the photo or render'
    m=unit(np.sum(list(photoset(None,{os.path.basename(hp).rsplit('.',1)[0]}).values()),0));sc=lambda i:float(emb(i,P)@m);fw=np.linalg.norm(P[234]-P[454])
    def reg(ix,g=1.25,f=.018):
        p=P[ix].astype(np.float32);h=cv2.convexHull(p)[:,0];c=h.mean(0);k=np.zeros(r.shape[:2],np.float32);cv2.fillPoly(k,[(c+(h-c)*g).astype(np.int32)],1.);return cv2.GaussianBlur(k,(0,0),f*fw)[...,None]
    R={'eyes':[reg([33,133,159,145,160,158,153,144],1.5),reg([362,263,386,374,385,387,380,373],1.5)],'brows':[reg([70,63,105,66,107,55,65,52,53,46],1.2),reg([300,293,334,296,336,285,295,282,283,276],1.2)],'nose':[reg([168,98,327,2,64,294,197],1.15)],'mouth':[reg([61,291,0,17,37,267,84,314,40,270,91,321],1.25)]}
    face=reg([10,338,297,332,284,251,389,356,454,323,361,288,397,365,379,378,400,377,152,148,176,149,150,136,172,58,132,93,234,127,162,21,54,103,67,109],1.,.015)
    R['cheeks/jaw/forehead']=[face*(1-np.clip(sum(sum(v) for v in R.values()),0,1))];R['whole face']=[face]
    mix=lambda x,y,k:(x*(1-k)+y*k).clip(0,255).astype(np.uint8);b0=sc(r);print('photo %.3f   render %.3f   (gain when the real part is pasted into the render)'%(sc(a),b0))
    for n,v in R.items():print('  %-21s %+.3f'%(n,sc(mix(r,a,np.clip(sum(v),0,1)))-b0))
if __name__=='__main__':
    a=sys.argv[1:]
    if len(a)<2 or a[0] not in('score','swap'):sys.exit(__doc__)
    if a[0]=='swap':swap(a[1],a[2])
    elif a[1]=='--dir':score(a[2],a[3:])
    else:score(None,a[1:])

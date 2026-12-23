"""Step 1. Sort the photos.   python 1_photos.py PHOTO_DIR
Finds the same person in every photo (group photos too), marks skin, hair and glasses, and suggests a weight for each photo.
Writes FACEWORK/photos.json (edit it by hand), sheet_photos.jpg (look at it) and ph/."""
import sys,os
from kit import *
import likeness as K,glob,onnxruntime as ort
fs=[f for f in sorted(glob.glob(sys.argv[1]+'/*')) if f.lower().rsplit('.',1)[-1] in('png','jpg','jpeg','heic','webp')];os.makedirs(W+'ph',exist_ok=True)
old=photos() if os.path.exists(W+'photos.json') else {};Z={}
for f in fs:
    k=''.join(c if c.isalnum() else '_' for c in os.path.basename(f).rsplit('.',1)[0]);im=K.load(f)
    if max(im.shape)>3000:s=3000/max(im.shape);im=cv2.resize(im,None,fx=s,fy=s,interpolation=cv2.INTER_AREA)
    if old.get(k,{}).get('mirrored'):im=im[:,::-1].copy()
    P=K.faces(im)
    if not P:print('no face found, left out:',k);continue
    Z[k]=(im,P,[K.emb(im,p) for p in P])
m=K.unit(sum(z[2][0] for z in Z.values()))
for _ in range(6):                                # agree on who the person is
    pick={k:int(np.argmax([e@m for e in z[2]])) for k,z in Z.items()};m=K.unit(sum(z[2][pick[k]]*max(z[2][pick[k]]@m,0)**2 for k,z in Z.items()))
net=ort.InferenceSession(KIT+'resnet34.onnx',providers=['CPUExecutionProvider']);rng=np.random.default_rng(3);col=rng.integers(40,255,(19,3)).astype(np.uint8);col[0]=0
def parse(im,p):
    """19 classes: 1 skin 2-3 brows 4-5 eyes 6 glasses 7-8 ears 9 earring 10 nose 11 mouth 12-13 lips 14 neck 16 clothes 17 hair 18 hat"""
    H,Wd=im.shape[:2];u=p[152]-p[10];an=np.arctan2(-u[0],u[1]);h=np.linalg.norm(u);c=(p[10]+p[152])/2-u*.12;acc=0;sc2=min(1,1000/max(H,Wd))
    for z in(2.0,1.55):
        s=512/(h*z);R=np.array([[np.cos(an),np.sin(an)],[-np.sin(an),np.cos(an)]])*s;M=np.c_[R,256-R@c].astype(np.float32);a=cv2.warpAffine(im,M,(512,512),flags=cv2.INTER_AREA,borderMode=cv2.BORDER_REPLICATE)[...,::-1]/255.
        o=net.run(None,{net.get_inputs()[0].name:((a-[.485,.456,.406])/[.229,.224,.225]).transpose(2,0,1)[None].astype(np.float32)})[0][0];o=np.exp(o-o.max(0));o/=o.sum(0);Mb=M.copy();Mb[:,:2]/=sc2
        acc=acc+np.stack([cv2.warpAffine(q,Mb,(int(Wd*sc2),int(H*sc2)),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP) for q in o])
    best=np.full((H,Wd),1e-3,np.float32);lab=np.zeros((H,Wd),np.uint8)
    for i,q in enumerate(acc):
        q=cv2.resize(q,(Wd,H));g=q>best;best[g]=q[g];lab[g]=i
    return lab
J={};L={};tiles=[];em={k:z[2][pick[k]] for k,z in Z.items()}
for k,(im,P,_) in Z.items():
    p=K.tighten(im,P[pick[k]]);L[k]=p;em[k]=K.emb(im,p);cv2.imwrite(W+f'ph/{k}.png',im,[cv2.IMWRITE_PNG_COMPRESSION,1]);lab=parse(im,p);np.save(W+f'ph/lab_{k}.npy',lab)
    c=(p.min(0)+p.max(0))/2;h=np.ptp(p,0).max()*.75;s=min(1.,220/h);M=np.float32([[s,0,220-c[0]*s],[0,s,220-c[1]*s]]);g=cv2.cvtColor(cv2.warpAffine(im,M,(440,440),flags=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY).astype(np.float32);b=g[110:330,110:330];sh=float(cv2.Laplacian(b,cv2.CV_32F).std()/(b.std()+8))
    q=lambda a,b_:np.linalg.norm(p[a]-p[b_]);ey=q(33,263);J[k]=dict(face_px=int(np.ptp(p,0).max()),sharp=round(sh,3),turn=round(float((p[4,0]-(p[234,0]+p[454,0])/2)/(q(234,454)+1)),2),mouth_open=round(float(q(13,14)/ey),3),eye_open=round(float((q(159,145)+q(386,374))/2/ey),3))
ce=K.ceiling(em);shm=np.median([j['sharp'] for j in J.values()]);eo=np.median([j['eye_open'] for j in J.values()])
for k,j in J.items():
    j['agree']=round(ce[k],2);w=np.clip(j['agree']/.75,0,1.15)**2*min(1,j['face_px']/450)**.6*min(1.2,j['sharp']/shm)**.35;j['weight']=round(float(w),2) if j['agree']>.35 else 0.
    j['rest']=bool(j['mouth_open']<.03 and j['eye_open']>.75*eo and j['weight']>0);j['mirrored']=False;j['hold_out']=False;j['focal']=None
    for a in('weight','rest','mirrored','hold_out','focal'):
        if k in old and a in old[k] and '--reset' not in sys.argv:j[a]=old[k][a]
tot=sum(j['weight'] for j in J.values())
for k in sorted(J,key=lambda k:-J[k]['weight']):
    j=J[k];im=cv2.imread(W+f'ph/{k}.png');p=L[k];lab=np.load(W+f'ph/lab_{k}.npy');c=(p.min(0)+p.max(0))/2;h=np.ptp(p,0).max()*.95;s=150/h;M=np.float32([[s,0,150-c[0]*s],[0,s,150-c[1]*s]])
    a=cv2.warpAffine(im,M,(300,300),flags=cv2.INTER_AREA);b=cv2.addWeighted(a,.5,cv2.warpAffine(col[lab],M,(300,300),flags=cv2.INTER_NEAREST),.5,0)
    for u in p@M[:,:2].T+M[:,2]:cv2.circle(b,(int(u[0]),int(u[1])),1,(0,255,0),-1)
    tiles.append(label(np.hstack([a,b]),f"{k[:26]} share {100*j['weight']/tot:.0f}% agree {j['agree']:.2f}{' REST' if j['rest'] else ''}"));print('%-32s share %4.1f%%  agree %.2f  face %4d px  sharp %.2f  turn %+.2f  mouth %.2f%s'%(k[:32],100*j['weight']/tot,j['agree'],j['face_px'],j['sharp'],j['turn'],j['mouth_open'],'  rest' if j['rest'] else ''))
while len(tiles)%3:tiles.append(tiles[0]*0+255)
cv2.imwrite(W+'sheet_photos.jpg',np.vstack([np.hstack(tiles[i:i+3]) for i in range(0,len(tiles),3)]));np.savez(W+'lms.npz',**L);json.dump(J,open(W+'photos.json','w'),indent=1)
print('\nNow look at sheet_photos.jpg and edit photos.json: weight 0 drops a photo, mirrored flips it (then run this again), hold_out keeps it for scoring only, rest marks a relaxed face.')

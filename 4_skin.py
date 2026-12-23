"""Step 4. First skin: colours every point of the head from all photos that see it, sharpest and straightest views first.
  python 4_skin.py head_a [--size 2048]     writes FACEWORK/skin.png, skin_cover.png (white = seen, black = guessed), head_mesh.npz for 5_scene.py
It is a preview skin: real marks are kept, nothing is smoothed or mirrored on purpose. Areas no photo sees (under hair and glasses) are filled with nearby colour.
Real glasses, hair, brows as hairs, pores and eyes come later in Blender; see SKILL.md."""
from kit import *
from multiprocessing.pool import ThreadPool
from scipy.ndimage import distance_transform_edt
def main(n,S=2048):
    V,cam,size=load_head(W+n+'.npz');J=photos();_,i,b=rast(np.c_[vt[:,0]*S,(1-vt[:,1])*S,np.ones(len(vt))],TT,S,S);tx=i>=0;t=T[i[tx]];b=b[tx];N0=len(t);lin=lambda x:(x/255.)**2.2
    def one(k):
        C=cam[k];X=V+np.tensordot(C['e'],E,1);p=project(X,C,size[k]);im=cv2.imread(W+f'ph/{k}.png');lab=np.load(W+f'ph/lab_{k}.npy');H,Wd=lab.shape;z,_,_=rast(p,TA,Wd,H);P=X@C['R'].T+C['t'];nn=vnorm(X)@C['R'].T;u=(p[t]*b[...,None]).sum(1);q=(P[t]*b[...,None]).sum(1);m=(nn[t]*b[...,None]).sum(1);cv=-(m*q).sum(1)/np.linalg.norm(q,axis=1)/(np.linalg.norm(m,axis=1)+1e-9)
        r=max(5,int(np.ptp(np.load(W+'lms.npz')[k],0).max()/60));far=lambda ids,m:cv2.distanceTransform(1-np.isin(lab,ids).astype(np.uint8),cv2.DIST_L2,5)-m      # distance to things that are not skin
        ed=np.minimum(far([17,18,4,5,16,0],r*.6),far([6],r*1.6));mk=np.where(np.isin(lab,[1,10,11,12,13,2,3,7,8,14]),np.clip(ed/(r*3),0,1),0)
        g=im.mean(2);base=np.median(g[lab==1]) if (lab==1).any() else 128;lens=(lab==6)&(cv2.erode(g.astype(np.uint8),np.ones((r,r),np.uint8))>.45*base)&(g<1.5*base);mk=np.maximum(mk,.04*lens).astype(np.float32)     # skin seen through clear lenses counts a little; the frame does not
        w=np.clip((cv-.3)/.6,0,1)**2*(u[:,2]<smp(z,u,cv2.INTER_NEAREST,0)+.15)*smp(mk,u)*J[k]['weight']*min(1,J[k]['face_px']/700);return lin(smp(im,u).astype(np.float32)).astype(np.float32),w.astype(np.float32)
    ks=list(cam);o=ThreadPool(3).map(one,ks);C_=np.stack([q[0] for q in o]);w=np.stack([q[1] for q in o]);y,x=np.where(tx)
    def low(val,wt,s):                               # smooth version of a per-point value, inside the texture
        q=8;g=np.zeros((S//q,S//q,3),np.float32);h=np.zeros((S//q,S//q),np.float32);j=(y//q)*(S//q)+x//q
        for c in range(3):g[...,c]=np.bincount(j,val[:,c]*wt,(S//q)**2).reshape(h.shape)
        h=np.bincount(j,wt,(S//q)**2).reshape(h.shape).astype(np.float32);a=cv2.GaussianBlur(g,(0,0),s/q);d=cv2.GaussianBlur(h,(0,0),s/q);v=np.where(d[...,None]>1e-4,a/(d[...,None]+1e-6),0);uv=np.c_[(x+.5)/q-.5,(y+.5)/q-.5,x*0.];return smp(v.astype(np.float32),uv,cv2.INTER_LINEAR),smp(d.astype(np.float32),uv)
    ref=(C_*w[...,None]).sum(0)/(w.sum(0)[:,None]+1e-6)
    for _ in range(3):                               # bring each photo to the shared colour and broad light, keep its fine detail
        num=0
        for q in range(len(ks)):
            ok=w[q]>.004
            if ok.sum()<500:w[q]=0;continue
            r=np.clip(np.where(ok[:,None],ref/(C_[q]+.004),0),.15,6);lo,dn=low(r.astype(np.float32),w[q],S/14);C_[q]*=np.where(dn[:,None]>1e-4,np.clip(lo,.3,3.5),1)
        ref=(C_*w[...,None]).sum(0)/(w.sum(0)[:,None]+1e-6)
    med=ref.copy()
    for _ in range(3):
        rb=w/(1+(np.abs(C_-med).mean(2)/(.12*med.mean(1)+.01))**2);med=(C_*rb[...,None]).sum(0)/(rb.sum(0)[:,None]+1e-6)
    sharp=rb**3;sharp/=sharp.max(0)+1e-9;fin=(C_*sharp[...,None]).sum(0)/(sharp.sum(0)[:,None]+1e-6);cov=np.clip(w.sum(0)/.06,0,1)
    im=np.zeros((S,S,3),np.float32);im[tx]=fin;im[tx]=np.where((raw[t]*b[...,None]).sum(1)[:,1:2]<-10.5,0,fin);cov=cov*((raw[t]*b[...,None]).sum(1)[:,1]>-10.5);cm=np.zeros((S,S),np.float32);cm[tx]=cov;good=cm>.5;ix=distance_transform_edt(~good,return_distances=False,return_indices=True);q=raw[t]*b[...,None];q=q.sum(1);face=(cov>.5)&(q[:,1]>-8)&(q[:,1]<3)&(np.abs(q[:,0])<6);base=np.median(fin[face],0);dist=distance_transform_edt(~good);far_=np.clip(dist/(S*.05),0,1)[...,None];near=im[ix[0],ix[1]]*(1-far_)+base*far_;near=cv2.resize(cv2.GaussianBlur(cv2.resize(near.astype(np.float32),None,fx=.125,fy=.125,interpolation=cv2.INTER_AREA),(0,0),S/8/50),(S,S),interpolation=cv2.INTER_CUBIC);a=np.clip(distance_transform_edt(good)/(S*.012),0,1)[...,None].astype(np.float32);im=im*a+near*(1-a)
    cv2.imwrite(W+'skin.png',(np.clip(im,0,1)**(1/2.2)*255).astype(np.uint8));cv2.imwrite(W+'skin_cover.png',(cm*255).astype(np.uint8));X=resting(V,cam);np.savez(W+'head_mesh.npz',V=X,F=F,FT=FT,mat=mat,mats=d['mats'],uv=vt,**{k+'_'+m:np.array(v) for k in cam for m,v in(('R',cam[k]['R']),('t',cam[k]['t']),('f',np.exp(cam[k]['lf'])),('size',size[k]))},cams=np.array(ks));print('seen by photos: %.0f%% of the texture. Saved skin.png and head_mesh.npz'%(100*good[tx].mean()))
a=sys.argv[1:];main(a[0],int(a[a.index('--size')+1]) if '--size' in a else 2048)

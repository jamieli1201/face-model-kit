# REFERENCE from an earlier build, not a standalone tool. Paths, photo keys and .npz inputs belong to that build.
# Read it for the method and settings, then adapt it. Triangulates traced eyelids.
# open-eye lids, traced in 3 sharp photos and triangulated
import sys;_c=sys.argv[1:];sys.path.insert(0,'PATH/TO/SCRIPTS');sys.argv=['x']
from tex2 import *
from scipy.interpolate import RBFInterpolator
from scipy.optimize import least_squares
V=load(_c[0]);lm=c['lm68'];eyei=[i for i,n in enumerate(ex) if n.startswith('eye')]
TR={}  # {(photo_key, side): dict(u=[(x,y)...upper lid inner->outer], l=[...lower lid])}
def frac(P,ts):
    P=np.array(P,float);s_=np.r_[0,np.cumsum(np.linalg.norm(np.diff(P,axis=0),axis=1))];return np.stack([np.interp(np.array(ts)*s_[-1],s_,P[:,a]) for a in(0,1)],1)
LI6={1:lm[42:48],-1:lm[[39,38,37,36,41,40]]}   # inner,up1,up2,outer,low-outer,low-inner
def neutralV(k,V):
    e=cam[k]['e'].copy();e[eyei]=0;return V+np.tensordot(e,E,1)
base={sg:V[LI6[sg]] for sg in(1,-1)}
def obs(k,sg):
    t=TR[(k,sg)];return np.vstack([frac(t['u'],[0,.36,.68,1.]),frac(t['l'],[.66,.34])])
def fun(x):
    X=x.reshape(6,3);o=[]
    for (k,sg) in TR:
        Xk=X*[sg,1,1]+(neutralV(k,V)[LI6[sg]]-V[LI6[sg]]);C=cam[k];P=Xk@C['R'].T+C['t'];f=np.exp(C['lf']);p=np.stack([f*P[:,0]/P[:,2]+size[k][0]/2,f*P[:,1]/P[:,2]+size[k][1]/2],1);o.append(((p-obs(k,sg))/f*C['t'][2]).ravel()*(1. if sg==1 else .7))
    m=(base[1]+base[-1]*[-1,1,1])/2;o.append(((X-m)*[.12,.12,1.1]).ravel());return np.concatenate(o)
x0=(base[1]+base[-1]*[-1,1,1])/2;r=least_squares(fun,x0.ravel());X=r.x.reshape(6,3);print('lid shift mm',((X-x0)*10).round(1).tolist(),'resid mm',10*np.sqrt(np.mean(r.fun[:-18]**2)))
bl=np.abs(d['E'][list(d['ex']).index('eyeBlink_L')][:,1])+np.abs(d['E'][list(d['ex']).index('eyeBlink_R')][:,1]);feat=np.c_[V,1.6*bl/bl.max()]
V2=V.copy()
for sg in(1,-1):
    ids=LI6[sg];tg=X*[sg,1,1];an=np.arange(NV);far=np.linalg.norm(V[an][:,None]-V[ids][None],axis=2).min(1);an=an[(far>1.15)&(far<3)&(raw[an,2]>4)][::7]
    f=RBFInterpolator(np.vstack([feat[ids],feat[an]]),np.vstack([tg-V[ids],np.zeros((len(an),3))]),kernel='linear');near=np.where((np.linalg.norm(V[:14062][:,None]-V[ids][None],axis=2).min(1)<2.2)&(raw[:14062,2]>4))[0];fa=np.linalg.norm(V[near][:,None]-V[ids][None],axis=2).min(1);V2[near]+=f(feat[near])*np.exp(-(np.clip(fa-.6,0,None)/.5)**2)[:,None]
save(V2,_c[1]);ims=[]
for (k,sg) in TR:
    Vk=neutralV(k,V2);C=cam[k];P=Vk@C['R'].T+C['t'];f=np.exp(C['lf']);p=np.stack([f*P[:,0]/P[:,2]+size[k][0]/2,f*P[:,1]/P[:,2]+size[k][1]/2],1);im=cv2.imread(R+f'ph/{k}.png');cc=p[LI6[sg]].mean(0);s_=np.ptp(p[LI6[sg]][:,0])*.75;z=200/s_;M=np.array([[z,0,200-cc[0]*z],[0,z,150-cc[1]*z]]);t=cv2.warpAffine(im,M,(400,300),flags=cv2.INTER_CUBIC);p=p*z+M[:,2]
    dep=P[:,2]
    for fc in d['q'][:9230]:
        fc=fc[fc>=0]
        if np.abs(p[fc]-[200,150]).max()<230 and dep[fc].max()<C['t'][2]-6:cv2.polylines(t,[p[fc].astype(int)],True,(0,255,0),1)
    ims.append(t)
cv2.imwrite(W2+'lids.jpg',np.vstack([np.hstack(ims[:2]),np.hstack(ims[2:])]))

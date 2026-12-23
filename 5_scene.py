"""Step 5. Starter Blender scene.   python3 5_scene.py OUT.blend [--light soft|top1] [--draft] [--clay] [--photo NAME]        (run with the Python that has bpy)
Head with skin, simple eyes, soft light, one fixed camera, plus a camera for every photo (Cam_<photo>) so any render can be laid over its photo
(--photo NAME renders through that one, same framing, at most 1000 px).
It is a bald preview to approve BEFORE hair. The camera, light and samples stay fixed for the whole job so that pictures stay comparable."""
import bpy,sys,os,math,numpy as np
from mathutils import Matrix,Vector
a=sys.argv[1:];W=os.path.abspath(os.path.expanduser(os.environ.get('FACEWORK','./work')))+'/';out=os.path.abspath(a[0]);light=a[a.index('--light')+1] if '--light' in a else 'soft';draft='--draft' in a;clay='--clay' in a
z=np.load(W+'head_mesh.npz');U=.01                              # base head is in cm, y up, face towards +z. Blender: metres, z up, face towards -y
B=np.array([[1,0,0],[0,0,-1],[0,1,0]],float);V=z['V']@B.T*U;F,FT,mat,uv=z['F'],z['FT'],z['mat'],z['uv'];mats=[str(m) for m in z['mats']]
bpy.ops.wm.read_factory_settings(use_empty=True);S=bpy.context.scene
def material(n,col,rough,sss=0,coat=0,spec=.5,img=None):
    m=bpy.data.materials.new(n);m.use_nodes=True;nt=m.node_tree;b=nt.nodes['Principled BSDF'];b.inputs['Base Color'].default_value=(*col,1);b.inputs['Roughness'].default_value=rough;b.inputs['Specular IOR Level'].default_value=spec;b.inputs['Coat Weight'].default_value=coat;b.inputs['Coat Roughness'].default_value=.015
    if sss:b.inputs['Subsurface Weight'].default_value=sss;b.inputs['Subsurface Radius'].default_value=(1,.32,.16);b.inputs['Subsurface Scale'].default_value=.0045
    if img:
        t=nt.nodes.new('ShaderNodeTexImage');t.image=bpy.data.images.load(img);nt.links.new(t.outputs[0],b.inputs['Base Color'])
        ns=nt.nodes.new('ShaderNodeTexNoise');ns.inputs['Scale'].default_value=420;ns.inputs['Detail'].default_value=3;co=nt.nodes.new('ShaderNodeTexCoord');nt.links.new(co.outputs['Object'],ns.inputs['Vector']);bp=nt.nodes.new('ShaderNodeBump');bp.inputs['Strength'].default_value=.12;bp.inputs['Distance'].default_value=.0004;nt.links.new(ns.outputs[0],bp.inputs['Height']);nt.links.new(bp.outputs[0],b.inputs['Normal'])
    return m
def obj(n,sel,ms,sub=1):
    f=F[sel];ft=FT[sel];mi=mat[sel];used=np.unique(f[f>=0]);new=np.full(len(V),-1);new[used]=np.arange(len(used));me=bpy.data.meshes.new(n);me.from_pydata(V[used].tolist(),[],[[int(new[i]) for i in q if i>=0] for q in f]);l=me.uv_layers.new(name='UVMap');l.data.foreach_set('uv',np.concatenate([uv[[i for i in q if i>=0]] for q in ft]).ravel());ids=sorted(set(mi.tolist()));[me.materials.append(ms[i]) for i in ids];me.polygons.foreach_set('material_index',[ids.index(i) for i in mi]);me.polygons.foreach_set('use_smooth',[True]*len(me.polygons));me.validate();me.update();o=bpy.data.objects.new(n,me);S.collection.objects.link(o)
    if sub:s=o.modifiers.new('Subdivision','SUBSURF');s.levels=1;s.render_levels=2
    return o
grey=(.42,.42,.42);sk=material('Skin',grey if clay else (.6,.4,.3),.5 if clay else .48,0 if clay else .22,0,.42,None if clay else W+'skin.png');gum=material('Mouth',grey if clay else (.25,.06,.06),.4);tee=material('Teeth',grey if clay else (.72,.68,.6),.25);m=dict(zip(range(4),[sk,sk,gum,tee]));H=obj('Head',mat<=1,m);obj('Mouth',np.isin(mat,[2,3]),m,0)
def eye(n,i):                                                   # a wet eyeball with a dark brown iris painted by distance from the middle; change the colours to match the person
    q=V[np.unique(F[mat==i][F[mat==i]>=0])];c=(q.min(0)+q.max(0))/2;e=material(n,grey,.4,0,1,.15);nt=e.node_tree;N=nt.nodes.new;co=N('ShaderNodeTexCoord');sb=N('ShaderNodeVectorMath');sb.operation='SUBTRACT';sb.inputs[1].default_value=c;fl=N('ShaderNodeVectorMath');fl.operation='MULTIPLY';fl.inputs[1].default_value=(1,0,1);ln=N('ShaderNodeVectorMath');ln.operation='LENGTH';mr=N('ShaderNodeMapRange');mr.inputs['From Max'].default_value=.0125;r=N('ShaderNodeValToRGB');k=nt.links.new;k(co.outputs['Object'],sb.inputs[0]);k(sb.outputs[0],fl.inputs[0]);k(fl.outputs[0],ln.inputs[0]);k(ln.outputs['Value'],mr.inputs['Value']);k(mr.outputs[0],r.inputs[0]);cr=r.color_ramp
    st=[(0,(.002,.002,.002)),(.15,(.002,.002,.002)),(.18,(.03,.015,.009)),(.38,(.018,.009,.006)),(.45,(.006,.004,.004)),(.52,(.40,.355,.325)),(1,(.44,.34,.31))]
    for p,cl in st[2:]:x=cr.elements.new(p);x.color=(*cl,1)
    el=sorted(cr.elements,key=lambda x:x.position);el[0].color=(*st[0][1],1);cr.elements.new(.15).color=(*st[1][1],1);max(cr.elements,key=lambda x:x.position).color=(*st[-1][1],1)
    k(r.outputs[0],nt.nodes['Principled BSDF'].inputs['Base Color']);obj(n,mat==i,{i:e});return c
ey=[eye('Eye L',4),eye('Eye R',6)];C=(ey[0]+ey[1])/2+np.array([0,0,-.012])
def cam(n,loc,tgt,lens):
    c=bpy.data.cameras.new(n);c.lens=lens;c.sensor_width=36;c.sensor_fit='HORIZONTAL';c.clip_start=.01;o=bpy.data.objects.new(n,c);S.collection.objects.link(o);o.location=loc;o.rotation_euler=(Vector(tgt)-Vector(loc)).to_track_quat('-Z','Y').to_euler();return o
S.camera=cam('Camera_main',C+[0,-.95,.0],C+[0,0,.002],105)                  # level with the face, about a metre away, portrait lens
for k in z['cams']:                                             # the photos' own cameras
    k=str(k);R,t,f,(w,h)=z[k+'_R'],z[k+'_t'],float(z[k+'_f']),z[k+'_size'];c=bpy.data.cameras.new('Cam_'+k);c.sensor_width=36;c.sensor_fit='HORIZONTAL';c.lens=f/w*36;c.clip_start=.01;o=bpy.data.objects.new('Cam_'+k,c);S.collection.objects.link(o);Rw=B@R.T@np.diag([1,-1,-1]);M=np.eye(4);M[:3,:3]=Rw;M[:3,3]=B@(-R.T@t)*U;o.matrix_world=Matrix(M.tolist());o['photo_size']=[int(w),int(h)];o.hide_render=True
def area(n,loc,e,size,col):
    l=bpy.data.lights.new(n,'AREA');l.energy=e;l.size=size;l.color=col;o=bpy.data.objects.new(n,l);S.collection.objects.link(o);o.location=C+np.array(loc);o.rotation_euler=(-Vector(loc)).to_track_quat('-Z','Y').to_euler()
wd=bpy.data.worlds.new('World');S.world=wd;wd.use_nodes=True;bg=wd.node_tree.nodes['Background']
if light=='top1':                                               # read out of the favourite build's file
    area('Key',(-.55,-.95,.55),12.5,.45,(1,.93,.85));area('Fill',(.9,-.8,.1),4.2,.9,(.85,.92,1));area('Rim',(.55,.75,.6),4,.4,(1,1,1));area('Rim2',(-.7,.6,.5),3,.4,(1,1,1));bg.inputs[0].default_value=(.42,.44,.47,1);bg.inputs[1].default_value=.45
else:                                                           # very soft window-like light: judged best in three of the builds
    area('Key',(-.45,-1.1,.5),13,1.5,(1,.96,.91));area('Fill',(.9,-.9,.1),6,1.4,(.93,.96,1));area('Rim',(.6,.8,.6),3,.6,(1,1,1));bg.inputs[0].default_value=(.45,.46,.48,1);bg.inputs[1].default_value=.55
S.render.engine='CYCLES';S.cycles.samples=24 if draft else 128;S.cycles.use_denoising=True;S.cycles.seed=0;S.render.resolution_x,S.render.resolution_y=(600,750) if draft else (1200,1500);S.view_settings.view_transform='AgX';S.view_settings.look='AgX - Medium High Contrast';S.render.film_transparent=False
S.render.image_settings.file_format='PNG';S.render.filepath=out.replace('.blend','.png');main=S.camera
if '--photo' in a:S.camera=bpy.data.objects['Cam_'+a[a.index('--photo')+1]];w,h=S.camera['photo_size'];q=min(1,1000/max(w,h));S.render.resolution_x,S.render.resolution_y=round(w*q),round(h*q)
bpy.ops.render.render(write_still=True);S.camera=main;bpy.ops.file.pack_all();S.render.resolution_x,S.render.resolution_y=1200,1500;S.cycles.samples=128;bpy.ops.wm.save_as_mainfile(filepath=out,compress=True)
bpy.ops.wm.open_mainfile(filepath=out);miss=[i.name for i in bpy.data.images if i.source=='FILE' and not i.packed_file];print('saved and reopened',out,'%.1f MB'%(os.path.getsize(out)/1e6),'objects',len(bpy.data.objects),'missing images',miss or 'none')

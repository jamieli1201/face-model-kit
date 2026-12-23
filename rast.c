#include <math.h>
#include <string.h>
// verts: x,y (pixel), iz (1/depth). out id, bary (perspective correct)
void rast(const double*v,const int*t,int nt,int W,int H,int*id,float*b,float*zb){
 for(long i=0;i<(long)W*H;i++){id[i]=-1;zb[i]=-1e30f;}
 for(int k=0;k<nt;k++){const double*A=v+3*t[3*k],*B=v+3*t[3*k+1],*C=v+3*t[3*k+2];
  double ar=(B[0]-A[0])*(C[1]-A[1])-(C[0]-A[0])*(B[1]-A[1]); if(fabs(ar)<1e-12)continue;
  int x0=ceil(fmin(A[0],fmin(B[0],C[0]))-.5),x1=floor(fmax(A[0],fmax(B[0],C[0]))-.5),y0=ceil(fmin(A[1],fmin(B[1],C[1]))-.5),y1=floor(fmax(A[1],fmax(B[1],C[1]))-.5);
  if(x0<0)x0=0;if(y0<0)y0=0;if(x1>=W)x1=W-1;if(y1>=H)y1=H-1;
  for(int y=y0;y<=y1;y++)for(int x=x0;x<=x1;x++){double px=x+.5,py=y+.5;
   double c=((B[0]-A[0])*(py-A[1])-(px-A[0])*(B[1]-A[1]))/ar,bb=((px-A[0])*(C[1]-A[1])-(C[0]-A[0])*(py-A[1]))/ar,a=1-bb-c;
   if(a<-1e-9||bb<-1e-9||c<-1e-9)continue; double z=a*A[2]+bb*B[2]+c*C[2]; long i=(long)y*W+x;
   if(z>zb[i]){zb[i]=z;id[i]=k;b[3*i]=a*A[2]/z;b[3*i+1]=bb*B[2]/z;b[3*i+2]=c*C[2]/z;}}}}

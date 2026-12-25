#include <math.h>
#include <stdlib.h>
#include <string.h>
typedef float F;
/* skinning: M = nseg x 12 (3x4 matrices), out positions and normals */
void skin(const F*v,const unsigned char*wi,const unsigned char*ww,int n,const F*M,const unsigned short*f,int nf,F*o,F*nr){
  for(int i=0;i<n;i++){F m[12]={0},ws=0;for(int k=0;k<4;k++)ws+=ww[4*i+k];for(int k=0;k<4;k++){F w=ww[4*i+k]/ws;if(w==0)continue;const F*q=M+12*wi[4*i+k];for(int j=0;j<12;j++)m[j]+=w*q[j];}
    const F*p=v+3*i;for(int r=0;r<3;r++)o[3*i+r]=m[4*r]*p[0]+m[4*r+1]*p[1]+m[4*r+2]*p[2]+m[4*r+3];}
  memset(nr,0,sizeof(F)*3*n);
  for(int t=0;t<nf;t++){const F*a=o+3*f[3*t],*b=o+3*f[3*t+1],*c=o+3*f[3*t+2];F u[3],w[3],x[3];for(int r=0;r<3;r++){u[r]=b[r]-a[r];w[r]=c[r]-a[r];}
    x[0]=u[1]*w[2]-u[2]*w[1];x[1]=u[2]*w[0]-u[0]*w[2];x[2]=u[0]*w[1]-u[1]*w[0];for(int k=0;k<3;k++)for(int r=0;r<3;r++)nr[3*f[3*t+k]+r]+=x[r];}
  for(int i=0;i<n;i++){F*x=nr+3*i,l=sqrtf(x[0]*x[0]+x[1]*x[1]+x[2]*x[2])+1e-12f;x[0]/=l;x[1]/=l;x[2]/=l;}}
/* depth map seen from the sun, S x S, returns origin and scale in fr */
#define EDGE(ax,ay,bx,by,px,py) (((bx)-(ax))*((py)-(ay))-((by)-(ay))*((px)-(ax)))
static void tri_depth(F*z,int W,int H,const F*a,const F*b,const F*c){
  F ar=EDGE(a[0],a[1],b[0],b[1],c[0],c[1]);if(fabsf(ar)<1e-6f)return;
  int x0=fmaxf(0,floorf(fminf(a[0],fminf(b[0],c[0])))),x1=fminf(W-1,ceilf(fmaxf(a[0],fmaxf(b[0],c[0])))),y0=fmaxf(0,floorf(fminf(a[1],fminf(b[1],c[1])))),y1=fminf(H-1,ceilf(fmaxf(a[1],fmaxf(b[1],c[1]))));
  for(int y=y0;y<=y1;y++)for(int x=x0;x<=x1;x++){F px=x+.5f,py=y+.5f,w0=EDGE(b[0],b[1],c[0],c[1],px,py)/ar,w1=EDGE(c[0],c[1],a[0],a[1],px,py)/ar,w2=1-w0-w1;if(w0<0||w1<0||w2<0)continue;F d=w0*a[2]+w1*b[2]+w2*c[2];if(d<z[y*W+x])z[y*W+x]=d;}}
/* layer: RGBZ float buffer at WxH (already supersampled). R,t,fo,cx,cy camera; sun = unit vector to the sun, world */
void draw(F*rgb,F*zb,int W,int H,const F*R,const F*t,F fo,F cx,F cy,const F*eye,const F*v,const F*nr,const unsigned char*mat,int n,const unsigned short*f,int nf,const F*pal,const F*sun,int S){
  F*p=malloc(sizeof(F)*3*n),*s=malloc(sizeof(F)*3*n),*sm=malloc(sizeof(F)*S*S);F up[3]={0,0,1},a1[3]={sun[1]*up[2]-sun[2]*up[1],sun[2]*up[0]-sun[0]*up[2],sun[0]*up[1]-sun[1]*up[0]},l=sqrtf(a1[0]*a1[0]+a1[1]*a1[1]+a1[2]*a1[2]);
  for(int r=0;r<3;r++)a1[r]/=l;F a2[3]={sun[1]*a1[2]-sun[2]*a1[1],sun[2]*a1[0]-sun[0]*a1[2],sun[0]*a1[1]-sun[1]*a1[0]};F lo[2]={1e9,1e9},hi[2]={-1e9,-1e9};
  for(int i=0;i<n;i++){const F*q=v+3*i;for(int r=0;r<3;r++)p[3*i+r]=R[3*r]*q[0]+R[3*r+1]*q[1]+R[3*r+2]*q[2]+t[r];F z=p[3*i+2];if(z<.3f){free(p);free(s);free(sm);return;}p[3*i]=cx+fo*p[3*i]/z;p[3*i+1]=cy+fo*p[3*i+1]/z;
    s[3*i]=q[0]*a1[0]+q[1]*a1[1]+q[2]*a1[2];s[3*i+1]=q[0]*a2[0]+q[1]*a2[1]+q[2]*a2[2];s[3*i+2]=-(q[0]*sun[0]+q[1]*sun[1]+q[2]*sun[2]);for(int r=0;r<2;r++){lo[r]=fminf(lo[r],s[3*i+r]);hi[r]=fmaxf(hi[r],s[3*i+r]);}}
  F sc=(S-4)/fmaxf(hi[0]-lo[0],hi[1]-lo[1]);for(int i=0;i<n;i++){s[3*i]=(s[3*i]-lo[0])*sc+2;s[3*i+1]=(s[3*i+1]-lo[1])*sc+2;}
  for(int i=0;i<S*S;i++)sm[i]=1e9;for(int k=0;k<nf;k++)tri_depth(sm,S,S,s+3*f[3*k],s+3*f[3*k+1],s+3*f[3*k+2]);
  for(int k=0;k<nf;k++){int ia=f[3*k],ib=f[3*k+1],ic=f[3*k+2];const F*a=p+3*ia,*b=p+3*ib,*c=p+3*ic;F ar=EDGE(a[0],a[1],b[0],b[1],c[0],c[1]);if(ar>=-1e-7f)continue; /* back faces */
    int xa=fmaxf(0,floorf(fminf(a[0],fminf(b[0],c[0])))),xb=fminf(W-1,ceilf(fmaxf(a[0],fmaxf(b[0],c[0])))),ya=fmaxf(0,floorf(fminf(a[1],fminf(b[1],c[1])))),yb=fminf(H-1,ceilf(fmaxf(a[1],fmaxf(b[1],c[1]))));
    F iz[3]={1/a[2],1/b[2],1/c[2]};
    for(int y=ya;y<=yb;y++)for(int x=xa;x<=xb;x++){F px=x+.5f,py=y+.5f,w0=EDGE(b[0],b[1],c[0],c[1],px,py)/ar,w1=EDGE(c[0],c[1],a[0],a[1],px,py)/ar,w2=1-w0-w1;if(w0<0||w1<0||w2<0)continue;
      F q=w0*iz[0]+w1*iz[1]+w2*iz[2],z=1/q;if(z>=zb[y*W+x])continue;zb[y*W+x]=z;w0*=iz[0]*z;w1*=iz[1]*z;w2*=iz[2]*z;
      F N[3],P[3],Q[3],ln=0,lv=0;for(int r=0;r<3;r++){N[r]=w0*nr[3*ia+r]+w1*nr[3*ib+r]+w2*nr[3*ic+r];P[r]=w0*v[3*ia+r]+w1*v[3*ib+r]+w2*v[3*ic+r];Q[r]=w0*s[3*ia+r]+w1*s[3*ib+r]+w2*s[3*ic+r];ln+=N[r]*N[r];}
      ln=1/sqrtf(ln+1e-12f);F E[3];for(int r=0;r<3;r++){N[r]*=ln;E[r]=eye[r]-P[r];lv+=E[r]*E[r];}lv=1/sqrtf(lv);for(int r=0;r<3;r++)E[r]*=lv;
      F nl=N[0]*sun[0]+N[1]*sun[1]+N[2]*sun[2],lit=0;for(int j=-1;j<=1;j++)for(int i=-1;i<=1;i++){int u=(int)(Q[0]+i*1.3f),w=(int)(Q[1]+j*1.3f);if(u>=0&&w>=0&&u<S&&w<S&&Q[2]>sm[w*S+u]+.022f)continue;lit+=1/9.f;}
      F df=fmaxf(0,nl)*lit,sky=.5f+.5f*N[2],ao=.55f+.45f*fminf(1,fmaxf(0,P[2]/.9f)),ne=fmaxf(0,N[0]*E[0]+N[1]*E[1]+N[2]*E[2]),fr=powf(1-ne,3.5f);F hv[3],hl=0;for(int r=0;r<3;r++){hv[r]=E[r]+sun[r];hl+=hv[r]*hv[r];}hl=1/sqrtf(hl);
      F nh=fmaxf(0,(N[0]*hv[0]+N[1]*hv[1]+N[2]*hv[2])*hl);F al[3]={w0*pal[4*mat[ia]]+w1*pal[4*mat[ib]]+w2*pal[4*mat[ic]],w0*pal[4*mat[ia]+1]+w1*pal[4*mat[ib]+1]+w2*pal[4*mat[ic]+1],w0*pal[4*mat[ia]+2]+w1*pal[4*mat[ib]+2]+w2*pal[4*mat[ic]+2]},gl=w0*pal[4*mat[ia]+3]+w1*pal[4*mat[ib]+3]+w2*pal[4*mat[ic]+3];
      F sp=gl*powf(nh,34)*lit*(nl>0);static const F SU[3]={1.02f,.97f,.88f},SK[3]={.36f,.41f,.48f},GR[3]={.10f,.15f,.08f};
      for(int r=0;r<3;r++)rgb[3*(y*W+x)+r]=al[r]*(SU[r]*df+(SK[r]*sky+GR[r]*(1-sky))*ao)+sp+.10f*fr*sky*SK[r];}}
  free(p);free(s);free(sm);}
/* flat mask of a mesh (used for the shadow on the grass), 2-D points already in pixels */
void mask(unsigned char*m,int W,int H,const F*p,const unsigned short*f,int nf){
  for(int k=0;k<nf;k++){const F*a=p+2*f[3*k],*b=p+2*f[3*k+1],*c=p+2*f[3*k+2];F ar=EDGE(a[0],a[1],b[0],b[1],c[0],c[1]);if(fabsf(ar)<1e-7f)continue;
    int x0=fmaxf(0,floorf(fminf(a[0],fminf(b[0],c[0])))),x1=fminf(W-1,ceilf(fmaxf(a[0],fmaxf(b[0],c[0])))),y0=fmaxf(0,floorf(fminf(a[1],fminf(b[1],c[1])))),y1=fminf(H-1,ceilf(fmaxf(a[1],fmaxf(b[1],c[1]))));
    for(int y=y0;y<=y1;y++)for(int x=x0;x<=x1;x++){F px=x+.5f,py=y+.5f,w0=EDGE(b[0],b[1],c[0],c[1],px,py)/ar,w1=EDGE(c[0],c[1],a[0],a[1],px,py)/ar;if(w0>=0&&w1>=0&&w0+w1<=1)m[y*W+x]=255;}}}
/* average SS x SS samples over the background, linear light -> display */
void resolve(unsigned char*img,int W,int H,const F*rgb,const F*zb,int SS){int w=W*SS;for(int y=0;y<H;y++)for(int x=0;x<W;x++){F c[3]={0,0,0};int n=0;for(int j=0;j<SS;j++)for(int i=0;i<SS;i++){int q=(y*SS+j)*w+x*SS+i;if(zb[q]<1e8f){n++;for(int r=0;r<3;r++){F v=rgb[3*q+r];v=v/(1+.18f*v)*1.12f;c[r]+=255*powf(v<1?v:1,1/2.2f);}}}
  if(n){F a=(F)n/(SS*SS);unsigned char*o=img+3*(y*W+x);for(int r=0;r<3;r++)o[r]=(1-a)*o[r]+c[r]/(SS*SS)+.5f;}}}

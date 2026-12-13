// CPU-растеризатор с оптической глубиной. Камера в соглашении OpenCV, строки R — оси камеры.
#include <algorithm>
#include <cmath>
#include <vector>
#include <array>
using std::max;
using std::min;
struct V {
    float x,y,z;
    V operator+(V a) const {return {x+a.x,y+a.y,z+a.z};}
    V operator-(V a) const {return {x-a.x,y-a.y,z-a.z};}
    V operator*(float s) const {return {s*x,s*y,s*z};}
    float dot(V a) const {return x*a.x+y*a.y+z*a.z;}
};
struct Camera {
    V c, right, down, axis;
    float f,w,h;
    V rot(V a) const {return {a.dot(right),a.dot(down),a.dot(axis)};}
    V project(V v) const {
        V p=rot(v-c);
        return {f*p.x/p.z+(w-1)/2,f*p.y/p.z+(h-1)/2,p.z};
    }
};
struct T{int a,b,c;};
struct UV{float u,v;};
struct RGB{unsigned char r,g,b;};
static V color(RGB q){return {(float)q.r,(float)q.g,(float)q.b};}
// Выбор камеры для грани по видимой площади с проверкой измеренной глубины.
extern "C" void assign(int n,const V* v,const V* normal,const T* faces,const Camera* cam,
        const float* depth,float* best,int* view,int index){
    int w=cam->w, h=cam->h;
    for(int i=0;i<n;++i){
        T t=faces[i];
        V p=(v[t.a]+v[t.b]+v[t.c])*(1.f/3);
        V d=cam->c-p;
        float z=-d.dot(cam->axis);
        if(z<.25f||z>7.f)continue;
        float area=(normal[t.a]+normal[t.b]+normal[t.c]).dot(d)/(3*z*z*z);
        if(area<=best[i])continue;
        V a=cam->project(p);
        if(!(a.x>3&&a.x<w-4&&a.y>3&&a.y<h-4))continue;
        float ref=depth[int(a.y+.5f)*w+int(a.x+.5f)];
        if(ref>0 && std::abs(ref-z)<.1f){
            best[i]=area;
            view[i]=index;
        }
    }
}
static V sample(const RGB* tex,int w,int h,float x,float y){
    x=std::clamp(x-.5f,0.f,w-1.01f);
    y=std::clamp(y-.5f,0.f,h-1.01f);
    int i=int(y)*w+int(x);
    x-=int(x);y-=int(y);
    return (color(tex[i])*(1-x)+color(tex[i+1])*x)*(1-y)
         + (color(tex[i+w])*(1-x)+color(tex[i+w+1])*x)*y;
}
extern "C" void triangles(int n,const V* v,const RGB* col,const T* faces,const Camera* cam,
        const UV* uv,const RGB* tex,int tw,int th,V* out,float* depth){
    int w=cam->w,h=cam->h;
    for(int i=0;i<n;++i){
        T t=faces[i];
        V a=cam->project(v[t.a]), b=cam->project(v[t.b]), c=cam->project(v[t.c]);
        if(min({a.z,b.z,c.z})<.08f)continue;
        int x0=max(0,(int)std::ceil(min({a.x,b.x,c.x}))),x1=min(w-1,(int)std::floor(max({a.x,b.x,c.x})));
        int y0=max(0,(int)std::ceil(min({a.y,b.y,c.y}))),y1=min(h-1,(int)std::floor(max({a.y,b.y,c.y})));
        if(x0>x1||y0>y1)continue;
        V u=b-a,l=c-a;
        float det=u.x*l.y-u.y*l.x;
        if(std::abs(det)<1e-8f)continue;
        for(int y=y0;y<=y1;++y)for(int x=x0;x<=x1;++x){
            int j=y*w+x;
            float q=((x-a.x)*l.y-(y-a.y)*l.x)/det,r=((y-a.y)*u.x-(x-a.x)*u.y)/det,p=1-q-r;
            if(min({p,q,r})<-1e-5f)continue;
            p/=a.z;q/=b.z;r/=c.z;
            float z=1/(p+q+r);
            if(depth[j]>0&&depth[j]<z)continue;
            depth[j]=z;p*=z;q*=z;r*=z;
            const UV* f=uv+i*3;
            if(tw&&f[0].u>=0){
                out[j]=sample(tex,tw,th,(p*f[0].u+q*f[1].u+r*f[2].u)*tw,(p*f[0].v+q*f[1].v+r*f[2].v)*th);
            }else out[j]=color(col[t.a])*p+color(col[t.b])*q+color(col[t.c])*r;
        }
    }
}
// Гауссианы в касательной плоскости. Проекция ковариации J (I - n nᵀ) Jᵀ.
// Интегрирование цвета и ожидаемого Z в порядке от ближних к дальним.
extern "C" void splat(int n,const V* v,const RGB* col,const V* normal,const Camera* cam,
        float radius,V* out,float* depth,float* alpha){
    int w=cam->w,h=cam->h;
    std::vector<std::pair<float,int>> order;
    for(int i=0;i<n;++i){
        V p=cam->project(v[i]);
        if(p.z>.1f&&p.x>-40&&p.x<w+40&&p.y>-40&&p.y<h+40)order.emplace_back(p.z,i);
    }
    std::sort(order.begin(),order.end());
    for(auto [z,i]:order){
        V p=cam->project(v[i]),a=cam->rot(normal[i]);
        if(!radius){
            int x=int(std::floor(p.x+.5f)),y=int(std::floor(p.y+.5f));
            if(x<0||y<0||x>=w||y>=h||depth[y*w+x])continue;
            out[y*w+x]=color(col[i]);depth[y*w+x]=z;alpha[y*w+x]=1;continue;
        }
        float u=(p.x-(w-1)*.5f)/cam->f,l=(p.y-(h-1)*.5f)/cam->f;
        float s=cam->f*radius/z;s*=s;
        float t=a.x-u*a.z,r=a.y-l*a.z;
        float xx=s*(1+u*u-t*t)+.25f,xy=s*(u*l-t*r),yy=s*(1+l*l-r*r)+.25f;
        float det=xx*yy-xy*xy;
        if(det<1e-8f)continue;
        int dx=int(std::ceil(3*std::sqrt(xx))),dy=int(std::ceil(3*std::sqrt(yy)));
        for(int y=max(0,int(p.y)-dy);y<=min(h-1,int(p.y)+dy);++y)
            for(int x=max(0,int(p.x)-dx);x<=min(w-1,int(p.x)+dx);++x){
                int j=y*w+x;
                if(alpha[j]>.995f)continue;
                float a1=x-p.x,b1=y-p.y,d=(yy*a1*a1-2*xy*a1*b1+xx*b1*b1)/det;
                if(d>9)continue;
                float weight=(1-alpha[j])*.95f*std::exp(-.5f*d);
                out[j]=out[j]+color(col[i])*weight;
                depth[j]+=weight*z;
                alpha[j]+=weight;
            }
    }
    for(int j=0;j<w*h;++j){
        if(alpha[j]<.5f){out[j]={};depth[j]=0;}
        else{out[j]=out[j]*(1/alpha[j]);depth[j]/=alpha[j];}
    }
}

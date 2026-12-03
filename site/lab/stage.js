// Shared by the SVG empty view and WebGL. Units are metres; Y is up.
export const home={a:.61,e:.42},aim=[-.15,1.08,.30],fov=37,floorY=-.006,gridY=floorY+.002,groundColor='#e2eae7';
export const orbitLimits={left:-.58,right:1.2,low:.27,high:.91};
function leftSweep(a){const n=Math.min(1,Math.max(0,(.28-a)/(.28-orbitLimits.left)));return n*n*(3-2*n)}
// At the extended side angle a narrow thumbnail should not crop a basin visible in the main view.
// Widen its lens without changing the shared robot-relative camera transform.
export function viewZoom(aspect,mainAspect,a){return 1+leftSweep(a)*(Math.min(1,aspect/mainAspect)-1)}
export function cameraPose(aspect,o=home){
 // Same robot-relative sweep for every layout. Reframe only inside the new arc.
 const u=leftSweep(o.a);
 const focus=[aim[0],aim[1]-.07*u,aim[2]-.47*u],r=(1.77+.17*u)*Math.max(1,1.55/aspect),ca=Math.cos(o.a),sa=Math.sin(o.a),ce=Math.cos(o.e),se=Math.sin(o.e),back=[-ce*ca,se,ce*sa];
 return {focus,eye:focus.map((x,i)=>x+r*back[i]),right:[sa,0,ca],up:[se*ca,ce,-se*sa],back}}
export const lines=[];
const extent=20,unit=.8;
for(let i=-extent/unit;i<=extent/unit;i++){const k=i*unit,fade=Math.max(.15,1-Math.abs(k)/extent),weight=(i%4===0?.47:.28)*fade,col=[226,234,231].map((x,j)=>Math.round(x+([111,143,139][j]-x)*weight).toString(16).padStart(2,'0')).join('');lines.push([[-extent,gridY,k],[extent,gridY,k],'#'+col],[[k,gridY,-extent],[k,gridY,extent],'#'+col])}
const dot=(a,b)=>a.reduce((v,x,i)=>v+x*b[i],0);
export function emptyPaths(w,h,mainAspect){const c=cameraPose(mainAspect),fy=1/Math.tan(fov*Math.PI/360),paths=new Map();
 function clipSpace(p){const d=p.map((n,i)=>n-c.eye[i]);return [dot(d,c.right)*fy*h/w,dot(d,c.up)*fy,-dot(d,c.back)]}
 function limits([x,y,z]){return [z-.035,z+x,z-x,z+y,z-y]}
 for(const [a,b,color] of lines){const u=clipSpace(a),v=clipSpace(b),l=limits(u),r=limits(v);let t0=0,t1=1;for(let i=0;i<5;i++){if(l[i]<0&&r[i]<0){t1=-1;break}if(l[i]<0)t0=Math.max(t0,l[i]/(l[i]-r[i]));if(r[i]<0)t1=Math.min(t1,l[i]/(l[i]-r[i]))}if(t1<=t0)continue;
 const at=t=>{const [x,y,z]=u.map((n,i)=>n+(v[i]-n)*t);return `${((1+x/z)*w/2).toFixed(2)} ${((1-y/z)*h/2).toFixed(2)}`};paths.set(color,(paths.get(color)||'')+'M'+at(t0)+'L'+at(t1))}return paths}

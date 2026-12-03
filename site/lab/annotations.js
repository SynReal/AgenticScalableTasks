import {Matrix4} from './assets/vendor/three.module.js';
const ns='http://www.w3.org/2000/svg',make=name=>document.createElementNS(ns,name),clamp=(x,a,b)=>Math.max(a,Math.min(b,x));
const overlay=document.querySelector('#bindings'),matrix=new Matrix4(),pv=new Matrix4(),measure=document.createElement('canvas').getContext('2d');
const nodes=['object','place'].map(kind=>{const group=make('g'),line=make('path'),tag=make('g'),box=make('rect'),text=make('text');group.setAttribute('class',kind);line.setAttribute('class','corners');box.setAttribute('rx',3);box.setAttribute('height',19);text.setAttribute('x',6);text.setAttribute('y',13.5);tag.append(box,text);group.append(line,tag);overlay.append(group);return {group,line,tag,box,text,width:0}});
let target=null,object=null;
// These are bindings in the selected scene record, not outcomes of playback.
const roles=['Object','Target'];
export function bind(s,points,words){
 object=s.obj;target=points;
 words.forEach((word,i)=>{const n=nodes[i],prefix=make('tspan');prefix.setAttribute('font-weight','400');prefix.textContent=roles[i]+': ';
  const style=getComputedStyle(n.text);measure.font=style.fontWeight+' '+style.fontSize+' '+style.fontFamily;
  n.text.replaceChildren(prefix,document.createTextNode(word));n.width=Math.ceil(measure.measureText(n.text.textContent).width)+13;n.box.setAttribute('width',n.width)});
 overlay.dataset.shown='false';
}
// Under a perspective camera an unclipped triangle's screen extrema are at its vertices.
// Project mesh positions (not an enclosing cuboid), and sample the actual named support for places.
function bounds(parts,m,w,h){const a=m.elements;let l=Infinity,r=-Infinity,t=Infinity,b=-Infinity;
 for(const p of parts)for(let i=0;i<p.length;i+=3){const x=p[i],y=p[i+1],z=p[i+2],cw=a[3]*x+a[7]*y+a[11]*z+a[15];if(cw<=0)continue;const sx=(1+(a[0]*x+a[4]*y+a[8]*z+a[12])/cw)*w*.5,sy=(1-(a[1]*x+a[5]*y+a[9]*z+a[13])/cw)*h*.5;l=Math.min(l,sx);r=Math.max(r,sx);t=Math.min(t,sy);b=Math.max(b,sy)}
 if(r<1||b<1||l>w-1||t>h-1)return null;return [clamp(l-2,1,w-1),clamp(t-2,1,h-1),clamp(r+2,1,w-1),clamp(b+2,1,h-1)]}
const geom=new WeakMap();function payload(o){const p=[];o.traverse(m=>{if(m.isMesh)p.push(m.geometry.attributes.position.array)});return p}
const overlap=(a,b)=>b?Math.max(0,Math.min(a[2],b[2])-Math.max(a[0],b[0]))*Math.max(0,Math.min(a[3],b[3])-Math.max(a[1],b[1])):0;
export function annotate(camera,w,h,ready){overlay.dataset.shown=String(ready);if(!ready||!object)return;
 pv.multiplyMatrices(camera.projectionMatrix,camera.matrixWorldInverse);matrix.multiplyMatrices(pv,object.matrixWorld);if(!geom.has(object))geom.set(object,payload(object));
 const pair=[bounds(geom.get(object),matrix,w,h),bounds([target],pv,w,h)],labels=[];
 pair.forEach((rect,i)=>{const n=nodes[i];n.group.style.display=rect?'':'none';if(!rect)return;const [l,t,r,b]=rect,d=Math.min(8,(r-l)*.3,(b-t)*.3);
 n.line.setAttribute('d',`M${l},${t+d}v${-d}h${d}M${r-d},${t}h${d}v${d}M${r},${b-d}v${d}h${-d}M${l+d},${b}h${-d}v${-d}`);
 const tw=n.width,options=[[l,t-22],[r-tw,t-22],[l,b+3],[r-tw,b+3],[r+3,t],[l-tw-3,t]],refs=[pair[1-i],rect];let min=Infinity,best;
 for(const [xx,yy] of options){const x=clamp(xx,2,w-tw-2),y=clamp(yy,2,h-21),a=[x,y,x+tw,y+19],cost=(labels.reduce((s,b)=>s+overlap(a,b),0)*10+refs.reduce((s,b)=>s+overlap(a,b),0))+Math.abs(x-xx)+Math.abs(y-yy);if(cost<min){min=cost;best=a}}
 labels.push(best);n.tag.setAttribute('transform',`translate(${best[0]} ${best[1]})`);
 });}

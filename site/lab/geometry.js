import * as T from './assets/vendor/three.module.js';
import {restoreMesh} from './mesh-wire.js';
import {readMesh,readImage} from './scene-data.js';
const pictures=new Map();
export function texture(file,image){if(!pictures.has(file))pictures.set(file,(image||readImage(file)).then(img=>{const map=new T.Texture(img);map.flipY=false;map.wrapS=map.wrapT=T.RepeatWrapping;map.colorSpace=T.SRGBColorSpace;map.needsUpdate=true;return map}).catch(e=>{pictures.delete(file);throw e}));return pictures.get(file)}
export async function model(key,raw=readMesh(key)){
 const arm=key.startsWith('arm'),{meta,bin:packed}=raw;
 const surfaces=meta.then(d=>Promise.all(d.mats.map(async info=>{const m=new T.MeshStandardMaterial({color:new T.Color(...info.color),roughness:Math.max(.23,info.rough),metalness:info.metal,side:T.DoubleSide});if(arm)m.color.convertSRGBToLinear();if(info.texture&&info.channel!=='worktop')m.map=await texture(info.texture);m.userData.channel=info.channel;return m})));
 const [d,bin,materials]=await Promise.all([meta,Promise.all([meta,packed]).then(([d,b])=>restoreMesh(b,d.parts)),surfaces]);
 const root=new T.Group(),nodes={'0':root};root.userData.anchors=d.anchors||{};
 for(const [id,n] of Object.entries(d.rig)){const g=new T.Group();g.name=n.name;new T.Matrix4().fromArray(n.matrix).decompose(g.position,g.quaternion,g.scale);nodes[id]=g}
 for(const [id,n] of Object.entries(d.rig))nodes[n.parent].add(nodes[id]);
 for(const part of d.parts){const geo=new T.BufferGeometry(),q=new Uint16Array(bin,part.p,part.n*3),p=new Float32Array(q.length);for(let n=0;n<p.length;n++)p[n]=part.lo[n%3]+q[n]*part.size[n%3]/65535;geo.setAttribute('position',new T.BufferAttribute(p,3));geo.setAttribute('normal',new T.BufferAttribute(new Int8Array(bin,part.norm,part.n*3),3,true));geo.setAttribute('uv',new T.BufferAttribute(new Float32Array(bin,part.uv,part.n*2),2));geo.setIndex(new T.BufferAttribute(new (part.large?Uint32Array:Uint16Array)(bin,part.i,part.count),1));const mesh=new T.Mesh(geo,materials[part.mat]);mesh.castShadow=true;mesh.receiveShadow=true;mesh.matrixAutoUpdate=false;nodes[part.anchor].add(mesh)}
 for(let i=0;i<d.parts.length;i++)if(d.parts[i].block){const mesh=root.children[i];mesh.userData.block=d.parts[i].block;mesh.matrixAutoUpdate=true}
 return root;
}
export function studio(renderer){const s=new T.Scene();s.background=new T.Color('#acb9c2');for(const [x,y,z,col,val] of [[-3,4,2,'#fff8ef',2.1],[2,3,-2,'#deefff',2],[0,-3,2,'#536b75',.65]]){const m=new T.Mesh(new T.PlaneGeometry(4,3),new T.MeshBasicMaterial({color:new T.Color(col).multiplyScalar(val),side:T.DoubleSide}));m.position.set(x,y,z);m.lookAt(0,0,0);s.add(m)}const pm=new T.PMREMGenerator(renderer),env=pm.fromScene(s,.06);pm.dispose();s.traverse(o=>{o.geometry?.dispose();o.material?.dispose()});return env.texture}

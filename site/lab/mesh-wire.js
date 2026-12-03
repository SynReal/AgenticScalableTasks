// Restore original vertex, UV, normal and triangle-index bytes. No extra quantization.
export function restoreMesh(bytes,parts){
 const src=new Uint8Array(bytes),size=new DataView(bytes).getUint32(4,true);
 if(src[0]!==78||src[1]!==57||src[2]!==77||src[3]!==49||size>64*1024*1024)throw Error('Invalid mesh format');
 const out=new ArrayBuffer(size),dst=new Uint8Array(out);let flag=8,start=8+parts.length*4;
 function restore(offset,rows,channels,wordSize){const mode=src[flag++],length=rows*channels*wordSize;
  if(mode>4||start+length>src.length||offset+length>size)throw Error('Incomplete mesh');
  if(mode===0)dst.set(src.subarray(start,start+length),offset);
  else{const cols=mode<=2?channels:1,stride=cols*wordSize,count=length/stride;
   for(let lane=0;lane<stride;lane++){let j=offset+lane;for(let s=start+lane*count,end=s+count;s<end;s++,j+=stride)dst[j]=src[s]}
   if(mode===2||mode===4){const View=wordSize===1?Uint8Array:wordSize===2?Uint16Array:Uint32Array,v=new View(out,offset,length/wordSize);for(let j=cols;j<v.length;j++)v[j]+=v[j-cols]}
  }start+=length;
 }
 for(const p of parts){restore(p.p,p.n,3,2);restore(p.uv,p.n,2,4);restore(p.norm,p.n,3,1);restore(p.i,p.count/3,3,p.large?4:2)}
 if(start!==src.length)throw Error('Unexpected mesh length');return out;
}

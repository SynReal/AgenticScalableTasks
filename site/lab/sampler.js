// Work from the authored records only. A wildcard is never a record value.
export function candidates(records,styles,instruction){
  return records.filter(row=>['object','target'].every(k=>instruction[k]==='any'||instruction[k]===row[k]))
    .flatMap(row=>styles(row).map(style=>({...row,style})));
}
export function sampleNine(pool,random=Math.random,isDark=()=>false){
  pool=[...new Map(pool.map(c=>[JSON.stringify([c.layout,c.object,c.target,c.style]),c])).values()];
  if(pool.length<9)return [];
  const used=new Map(),counts=Array.from({length:5},()=>new Map()),batch=[];
  const facets=c=>[c.object,c.target,c.layout,...c.style.split('/')];
  const dark=[],light=[];for(const c of pool)(isDark(c)?dark:light).push(c);
  const darkBudget=dark.length&&light.length?1+Math.floor(random()*2):dark.length?9:0;
  let darkCount=0;const boardOnly=pool.every(c=>c.target==='board');
  while(batch.length<9){
    let eligible=darkCount===darkBudget?light:9-batch.length===darkBudget-darkCount?dark:pool;
    eligible=eligible.filter(c=>!used.has(c));if(!eligible.length)eligible=pool.filter(c=>!used.has(c));
    if(boardOnly){const unseen=eligible.filter(c=>!counts[2].has(c.layout));if(unseen.length)eligible=unseen}
    const min=Math.min(...eligible.map(c=>used.get(c)||0));let best=-Infinity,winner;
    for(const c of eligible){
      if((used.get(c)||0)!==min)continue;
      const score=facets(c).reduce((sum,v,i)=>sum+[5,5,3,1.5,1][i]/(1+(counts[i].get(v)||0)),0)+random()*.65;
      if(score>best){best=score;winner=c}
    }
    used.set(winner,1+min);if(isDark(winner))darkCount++;facets(winner).forEach((v,i)=>counts[i].set(v,1+(counts[i].get(v)||0)));batch.push({...winner});
  }
  for(let i=batch.length-1;i>0;i--){const j=Math.floor(random()*(i+1));[batch[i],batch[j]]=[batch[j],batch[i]]}
  return batch;
}

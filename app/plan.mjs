import {createOfficialConstructionPlanner,officialConstructionCandidate} from '../server/taskComposition/officialConstructionPlan.mjs';
import {compositionDigest} from '../server/taskComposition/contracts.mjs';
export {officialConstructionCandidate};
export function planner(c,list,requestModel){
  const rows=c.tasks, h=compositionDigest(rows), sc=c.components;
  return createOfficialConstructionPlanner({requestModel,inventory:{snapshot:()=>c},
    installedTasks:{summary:()=>({digest:h}),get:n=>{const r=rows.find(x=>x.name===n);if(!r)throw Error('Unknown installed task: '+n);return r},
      search:({cursor,limit})=>{const i=Number(cursor)||0;return {candidates:rows.slice(i,i+limit),nextCursor:i+limit<rows.length?String(i+limit):null}}},
    savedTaskScenes:{snapshot:({taskClass})=>({unknownCount:0,configurations:list().filter(x=>!taskClass||x.taskClass===taskClass)})},
    componentIndex:{select:({layoutIds,styleIds})=>({layouts:sc.layouts.filter(x=>!layoutIds||layoutIds.includes(x.id)),styles:sc.styles.filter(x=>!styleIds||styleIds.includes(x.id)),inventoryDigest:sc.digest})}});
}

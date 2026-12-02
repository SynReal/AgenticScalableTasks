// Conservative source extraction. These are quoted facts, never profile defaults.
// Unknown wording stays with the language interpreter and normal admission checks.
const englishNumbers = { one:1, two:2, three:3, four:4, five:5, six:6, seven:7, eight:8, nine:9, ten:10,
  eleven:11, twelve:12, thirteen:13, fourteen:14, fifteen:15, sixteen:16, seventeen:17, eighteen:18,
  nineteen:19, twenty:20, thirty:30, forty:40, fifty:50, sixty:60, seventy:70, eighty:80, ninety:90 };
const digits = {零:0,〇:0,一:1,二:2,两:2,三:3,四:4,五:5,六:6,七:7,八:8,九:9};
export function sourceNumber(text) {
  if (/^-?(?:\d+(?:\.\d+)?|\.\d+)$/.test(text)) return Number(text);
  const word = text.toLowerCase();
  if (Object.hasOwn(englishNumbers,word)) return englishNumbers[word];
  if (/^[零〇一二两三四五六七八九]$/.test(text)) return digits[text];
  const tens = /^([一二两三四五六七八九])?十([一二三四五六七八九])?$/.exec(text);
  return tens ? (tens[1] ? digits[tens[1]] : 1)*10+(tens[2] ? digits[tens[2]] : 0) : null;
}
export function quotedNumbers(quote, field) {
  const values = [...quote.matchAll(/-?(?:\d+(?:\.\d+)?|\.\d+)|[零〇一二两三四五六七八九十百千]+|\b[a-z]+\b/gi)]
    .map(match=>sourceNumber(match[0])).filter(value=>value!==null);
  if (['count','object_count','episode_count'].includes(field) && /\b(?:a|an)\s+[a-z]/i.test(quote)) values.push(1);
  return values;
}

const resourceTokens = /\b(?:assets|tasks):[A-Za-z0-9_.:/@-]+/g;
export function withoutResourceIdentifiers(text) {
  return text.replace(resourceTokens, token=>' '.repeat(token.length));
}

export function extractSourceRequirements(context, profiles = []) {
  const resourceRoles=new Map();
  for(const profile of profiles) for(const role of ['scene','robot','object']) {
    const ref=profile.resources?.[role]?.reference;
    if(!ref)continue;
    for(const value of [ref.resourceId,`${ref.resourceId}@${ref.versionId}`]) {
      if(resourceRoles.has(value)&&resourceRoles.get(value)!==role)resourceRoles.set(value,null);
      else if(!resourceRoles.has(value))resourceRoles.set(value,role);
    }
  }
  return context.clauses.map(clause=>{
    const requirements=[];
    let completeClause=null;
    const add=(field,value,unit,quote)=>{
      if (value!==null && !requirements.some(row=>row.field===field&&row.value===value)) {
        requirements.push({field,value,unit,quote});
      }
    };
    const text=clause.text;
    const meaning=withoutResourceIdentifiers(text);
    if (isDrawerRangeVariation(text)) add('variation','drawer_reset_ranges','text',text);
    if (isObjectRotationVariation(text)) add('variation','object_rotation_ranges','text',text);
    // IDs are opaque. Only exact server-resolved references supply a role;
    // a name substring cannot authorize a goal or prove resource compatibility.
    if(!/\b(?:not|never|avoid|without|except|exclude|instead|other than)\b|don't|不要|不得|别用|不用|排除|而非|除外/i.test(meaning)) {
      for(const match of text.matchAll(resourceTokens)) {
        const role=resourceRoles.get(match[0]);
        if(role)add(role,match[0],'text',match[0]);
      }
      const tokens=[...text.matchAll(resourceTokens)];
      if(tokens.length===1 && resourceRoles.get(tokens[0][0])
        && /^(?:(?:use|choose|select|with|scene|robot|object)(?:\s+the)?\s*:?\s*|(?:使用|选用|选择|用|场景|机器人|物品|从库插入)\s*[:：]?\s*)$/i.test(meaning.trim())) {
        completeClause='select_resource';
      }
    }
    // A quantity of objects "创建两个杯子的任务" is not a task count.
    const zh=/(?:创建|新建|建立|生成|制作)\s*([\d零〇一二两三四五六七八九十]+)\s*(?:个|项)\s*([^;；,，。\n]{0,80}?)任务/g;
    for (const match of text.matchAll(zh)) {
      if (!/^(?:水杯|杯子|物品|对象|机器人实例)/.test(match[2]) && (!match[2].startsWith('机器人') || match[2]==='机器人')) {
        add('count',sourceNumber(match[1]),'count',match[0]);
      }
    }
    const en=/\b(?:create|make|set\s+up)\s+(\d+|[a-z]+)\s+(?:(?!(?:for|with|and|to|cups|couple|few|dozen|pair|hundred|thousand)\b)[a-z][\w-]*\s+){0,6}tasks?\b(?!\s+(?:collection|set|batch|group|library)\b)/gi;
    for (const match of text.matchAll(en)) {
      if (/^(?:a|an)$/i.test(match[1]) && /tasks$/i.test(match[0])) continue;
      add('count',/^(?:a|an)$/i.test(match[1])?1:sourceNumber(match[1]),'count',match[0]);
    }
    for (const match of text.matchAll(/([\d零〇一二两三四五六七八九十]+)\s*(?:个)?回合|\b(\d+|[a-z]+)\s+(?:episodes?|executions?)\b/gi)) {
      add('episode_count',sourceNumber(match[1]||match[2]),'count',match[0]);
    }
    if (/(?:fixed|固定)/i.test(text) && /robot|机器人/i.test(text) && /object|物品/i.test(text)
      && !/(?:do not|don't|not fixed|不要|不必|不得|不固定)/i.test(text)) add('reset_mode','fixed_state','text',text);
    // Naming a supported goal also matters in consultations, not just creation.
    const goal=/(?:close[ _-]*drawer|\bclose\b(?:\s+(?:the|a|native|original|left)){0,4}\s+drawer\b|(?:关闭|关|合上)(?:原生|左侧|这个|该|的)?抽屉)/gi;
    for (const match of meaning.matchAll(goal)) {
      if (!/(?:\bnot|\bdon't|\bavoid|不要|别|不|而非)\s*$/i.test(meaning.slice(0,match.index))) add('goal','close_drawer','text',match[0]);
    }
    for (const match of meaning.matchAll(/(?:open[ _-]*drawer|\bopen\b(?:\s+(?:the|a|native|original|left)){0,4}\s+drawer\b|(?:打开|拉开)(?:原生|左侧|这个|该|的)?抽屉)/gi)) {
      if (!/(?:\bnot|\bdon't|\bavoid|不要|别|不|而非)\s*$/i.test(meaning.slice(0,match.index))) add('goal','open_drawer','text',match[0]);
    }
    // An explicit template name remains a requested goal even if a separate
    // resource requirement is unsupported. A bare sink mention is not a goal.
    for (const match of meaning.matchAll(/\b(?:PickPlace)?counter[ _-]*to[ _-]*sink\b/gi)) {
      const prefix=meaning.slice(0,match.index);
      if (!/(?:\bnot|\bnever|\bwithout|\bdon't|\bdo not|不要|别|不得|而非)\s*(?:(?:use|create|make|a|an|the)\s+|创建|使用|一个){0,5}\s*$/i.test(prefix)) {
        add('goal','counter_to_sink','text',match[0]);
      }
    }
    if (/^(?:retain|keep|preserve|use)\s+(?:the\s+)?(?:remaining\s+)?(?:original\s+)?native\s+reset(?:\s+(?:behavior|behaviour|settings))?(?:\s+unchanged)?\.?$/i.test(text)
      || /^(?:其余|其他)?(?:保持|保留|沿用|使用|用)(?:其余|其他)?(?:原有|原生)的?重置(?:行为|设置)?(?:不变)?$/.test(text)) {
      add('reset_mode','native_reset','text',text);
      // Only this whole-clause grammar proves that an operation label did not
      // hide another condition. Partial matches never grant complete coverage.
      completeClause='preserve_native_reset';
    }
    if (/^(?:保留|沿用|使用)(?:原有的?|原生的?)(?:物品|对象)?(?:摆放|放置)?(?:采样|采样器|采样分布)$/.test(text)
      || /^(?:retain|keep|use)\s+(?:the\s+)?(?:original\s+)?native\s+(?:object\s+)?(?:placement\s+)?(?:sampling|sampler|sampling distribution)\.?$/i.test(text)) {
      add('reset_distribution','native','text',text);
    }
    return {clauseId:clause.clauseId,requirements,completeClause,
      operationalConstraint:isTaskEpisodeDistinction(text)?'task_episode_distinction':null};
  });
}

export function isTaskEpisodeDistinction(text) {
  return /^(?:do not|don't)\s+(?:count|treat)\s+(?:(?:those|the|these|\d+)\s+)?episodes?\s+as\s+(?:\d+\s+)?(?:(?:unique|distinct)\s+)?tasks?\.?$/i.test(text)
    || /^(?:不要|不能|不应)(?:把|将)?\s*(?:这(?:些)?|\d+)?\s*回合(?:数)?(?:算成|当作|算作|视为)\s*(?:\d+)?\s*(?:个)?任务$/.test(text);
}

export function semanticValueGrounded(field,value,text) {
  if (field==='variation') return value==='drawer_reset_ranges' ? isDrawerRangeVariation(text) : value==='object_rotation_ranges' && isObjectRotationVariation(text);
  if (field==='goal' && value==='open_drawer' && /\b(?:do not|don't|never|not)\s+open\b.{0,30}\bdrawer|(?:不要|别|不得|不应)\s*(?:打开|拉开).{0,6}抽屉/i.test(text)) return false;
  if (field==='goal' && value==='close_drawer' && /\b(?:do not|don't|never|not)\s+close\b.{0,30}\bdrawer|(?:不要|别|不得|不应)\s*(?:关闭|关|合上).{0,6}抽屉/i.test(text)) return false;
  if (field==='reset_distribution' && value==='uniform') return /uniform|均匀/i.test(text);
  if (field==='reset_distribution' && value==='native') return /native|original|原生|原有/i.test(text)&&/sampl|placement|reset|采样|重置|摆放|放置/i.test(text);
  if (field==='reset_mode' && value==='native_reset') return /native|original|原生|原有/i.test(text)&&/sampl|placement|reset|采样|重置|摆放|放置/i.test(text);
  if (field==='reset_mode' && value==='fixed_state') return /fixed|freeze|constant|固定|不变/i.test(text);
  if (field==='reset_timing' && value==='construction') return /at (?:creation|construction)|when (?:creating|constructing)|创建时|构建时/i.test(text);
  if (field==='reset_timing' && value==='reset') return /reset|(?:each|every|per)\s+episode|重置|每.{0,4}回合/i.test(text);
  return true;
}

export function isDrawerRangeVariation(text) {
  if (/\b(?:not|never|don't|do not|without)\b|不要|不得|禁止|不允许|不改变|保持.*不变/i.test(text)) return false;
  return /(?:vary|different|varying)\b.{0,50}\bdrawer\b.{0,30}\b(?:reset|opening)\b.{0,20}\branges?\b/i.test(text)
    || /\bdrawer\b.{0,30}\b(?:reset|opening)\b.{0,20}\branges?\b.{0,30}\b(?:vary|different|varying)\b/i.test(text)
    || /(?:允许|变化|不同|改变).{0,20}抽屉.{0,15}(?:重置|开度|开合).{0,15}(?:范围|区间)/.test(text)
    || /抽屉.{0,15}(?:重置|开度|开合).{0,15}(?:范围|区间).{0,15}(?:变化|不同)/.test(text);
}

export function isObjectRotationVariation(text) {
  if (/\b(?:not|never|don't|do not|without)\b|不要|不得|禁止|不允许|不改变|保持.*不变/i.test(text)) return false;
  return /(?:vary|different|varying)\b.{0,50}\b(?:cup|object|mug)\b.{0,30}\b(?:initial |reset )?(?:orientation|rotation)\b.{0,20}\branges?\b/i.test(text)
    || /(?:允许|变化|不同|改变).{0,20}(?:杯子|杯|物品).{0,15}(?:朝向|旋转|方向).{0,15}(?:范围|区间)/.test(text);
}

export function isGenericSelectionClause(text,role) {
  const roles={scene:/scene|场景/i,robot:/robot|机器人/i,object:/object|cup|mug|物品|杯子|杯/i};
  if (!roles[role]?.test(text) || !/自动|任选|任意|你来选|选择|choose|select|automatic/i.test(text)) return false;
  // Only a complete, generic delegation grammar may widen a short quote.
  // A named resource such as UR5 or an asset ID leaves unmatched text.
  const remainder=text.toLowerCase()
    .replace(/\b(?:automatically|automatic|choose|select|any|a|an|one|the|and|or|compatible|existing|available|scene|scenes|robot|robots|object|objects|cup|cups|mug|mugs|from|in|library|asset|assets)\b/g,'')
    .replace(/自动|任选|任意|你来选|选择|兼容的?|已有的?|现有的?|从|库中|库里|物品库|资产库|库|场景|机器人|物品|杯子|杯|和|与|、|的/g,'')
    .replace(/[\s,.，。:：-]/g,'');
  return remainder==='';
}

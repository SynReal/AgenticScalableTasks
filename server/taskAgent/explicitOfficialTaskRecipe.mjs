export function explicitOfficialTaskRecipe(payload) {
  if (payload?.dialogue && payload.dialogue.length > 1) return null;
  const match = /^创建官方原生任务草稿[：:]\s*([A-Z][A-Za-z0-9]{1,127})[，,]\s*layout=(\d{1,2})[，,]\s*style=(\d{1,2})[。.]?$/u
    .exec(String(payload?.text || '').trim());
  return match ? { taskClass: match[1], layoutId: Number(match[2]), styleId: Number(match[3]) } : null;
}

// Routing intent only: the domain planner still interprets every object,
// action and constraint and may ask for clarification. Only an explicit new
// preview draft is eligible; ordinary dialogue keeps its original tool loop.
export function requestsNewPreviewDraft(payload) {
  if (payload?.revision !== 1 || payload.dialogue?.length !== 1) return false;
  const text = payload.text.trim();
  if (payload.dialogue[0].user !== payload.text ||
      /[?？]|是否|能否|能不能|可不可以|是不是|如果|假如|除非|不要|先别|暂不|不用|不需要|先问|先确认|复述|解释|讨论|已有|上次|刚才|保存并执行|\b(?:if|unless|don't|do not|explain|existing|previous|before)\b/iu.test(text)) return false;
  return /^(?:(?:请|帮我|请帮我)\s*)?(?:创建|生成|新建|构造)/u.test(text)
    && /(?:新(?:的|建)?(?:待?预览)?(?:任务)?草稿|待预览(?:的)?(?:任务)?草稿)/u.test(text)
    || /^(?:please\s+)?(?:create|generate|build)\b[\s\S]*\b(?:new|preview)\s+(?:task\s+)?draft\b/iu.test(text);
}

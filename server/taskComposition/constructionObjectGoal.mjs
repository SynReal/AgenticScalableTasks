import { compositionCatalogError as fail } from './catalogDescriptions.mjs';
import { sourceNumber } from './sourceRequirements.mjs';

// Narrow, versioned construction extension. Counts here are objects in EACH
// task, never the number of independently generated task packages.
export const cupGoalSchema = { anyOf: [{ type: 'null' }, {
  type: 'object', additionalProperties: false,
  properties: { type: { enum: ['cups_to_sink'] }, objectCount: { type: 'integer', minimum: 1, maximum: 3 },
    objectQuote: { type: 'string' }, countQuote: { type: 'string' }, destinationQuote: { type: 'string' } },
  required: ['type', 'objectCount', 'objectQuote', 'countQuote', 'destinationQuote'],
}] };

export function cupCountFacts(text) {
  return [...String(text).matchAll(/([\d零〇一二两三四五六七八九十]+)\s*(?:个|只)?\s*(?:水杯|杯子)|\b(\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+(?:drinking\s+|water\s+)?cups?\b/gi)]
    .map(m => ({ count: sourceNumber(m[1] || m[2]), quote: m[0] }));
}

export function validateObjectGoal(plan, payload) {
  const goal = plan.objectGoal;
  const turns = payload.dialogue?.length ? payload.dialogue.map(t => t.user) : [payload.text];
  const latestCounts = [...turns].reverse().map(cupCountFacts).find(f => f.length) || [];
  if (!goal) {
    if (!plan.teamGoal && plan.taskClass === 'PickPlaceCounterToSink' && latestCounts.length)
      throw fail(422, 'CONSTRUCTION_OBJECT_GOAL_MISSING', '杯子数量没有写入任务目标，不能降级成默认单物体任务。');
    return;
  }
  const bad = () => fail(422, 'CONSTRUCTION_OBJECT_GOAL_INVALID', '水杯入槽目标或杯子数量未绑定完整用户要求。');
  if (goal.type !== 'cups_to_sink' || plan.taskClass !== 'PickPlaceCounterToSink'
    || !Number.isInteger(goal.objectCount) || goal.objectCount < 1 || goal.objectCount > 3
    || ![goal.objectQuote, goal.countQuote, goal.destinationQuote].every(q => q?.trim() && turns.some(t => t.includes(q)))
    || !/(水杯|杯子|\bcups?\b)/i.test(goal.objectQuote) || !/(水槽|\bsink\b)/i.test(goal.destinationQuote)
    || !cupCountFacts(goal.countQuote).some(f => f.count === goal.objectCount)
    || latestCounts.some(f => f.count !== goal.objectCount)) throw bad();
  if (plan.targetConstraints.length) throw fail(422, 'CONSTRUCTION_OBJECT_GOAL_RELATION_UNSUPPORTED',
    '多杯任务暂不支持指定杯子模型相同或不同；不会自动忽略这个要求。');
}

export function verifyObjectGoalEvidence(construction, evidence, admission) {
  if (!construction.objectGoal) return;
  const bad = () => fail(409, 'CONSTRUCTION_OBJECT_GOAL_CHANGED', '多杯任务的数量、成功条件或来源证据发生变化。');
  const count = construction.objectGoal.objectCount;
  const names = Array.from({ length: count }, (_, i) => `cup_${i + 1}`);
  if (construction.taskClass !== 'PickPlaceCounterToSink' || construction.objectGoal.type !== 'cups_to_sink'
    || !Number.isInteger(count) || count < 1 || count > 3
    || evidence?.schemaVersion !== 'robocasa-cups-to-sink-goal/1' || evidence.objectCount !== count
    || evidence.successRule !== 'all_cups_inside_sink_and_gripper_released'
    || evidence.initialSuccess !== false || evidence.executionValidation !== 'not_performed'
    || !/^[a-f0-9]{64}$/.test(evidence.runtimeSha256 || '')
    || !Array.isArray(evidence.objects) || evidence.objects.length !== count
    || evidence.objects.some((o, i) => o.name !== names[i] || !['cup', 'glass_cup'].includes(o.category))
    || !evidence.destination?.name) throw bad();
  for (const target of [...evidence.objects, evidence.destination]) {
    const kind = target === evidence.destination ? 'fixture' : 'object';
    const component = admission.components.find(c => c.kind === kind && c.instance === target.name);
    const source = admission.sourceFiles.find(f => f.path === target.modelPath);
    if (!component || component.modelPath !== target.modelPath || !source || source.sha256 !== target.sourceSha256
      || kind === 'object' && component.category !== target.category) throw bad();
  }
  if (admission.components.filter(c => c.kind === 'object').length !== count) throw bad();
}

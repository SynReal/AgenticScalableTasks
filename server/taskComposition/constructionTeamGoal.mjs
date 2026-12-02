import { compositionCatalogError as fail } from './catalogDescriptions.mjs';

const string = { type: 'string' };
const object = properties => ({ type: 'object', properties, required: Object.keys(properties), additionalProperties: false });
export const teamGoalSchema = { anyOf: [{ type: 'null' }, object({
  type: { enum: ['two_robot_handoff_to_sink'] }, objectCount: { type: 'integer', enum: [1] },
  objectQuote: string, collaborationQuote: string, destinationQuote: string,
})] };

export function hasTwoRobotIntent(text) {
  return /(?:两个|2\s*个|双|两台)\s*(?:机器人|机械臂)|(?:two|2)\s*robots?|multi[- ]?robot|机器人协作|协同作业/i.test(String(text || ''));
}

export function validateTeamGoal(plan, payload) {
  const goal = plan.teamGoal;
  if (!goal) {
    if (hasTwoRobotIntent(payload.text) && !plan.unresolved.length) {
      return { status: 'needs_input', unresolved: ['我理解您需要两台机器人协作。请说明要移动什么物品、最终放到哪里，以及希望两台机器人如何分工；目前可原生构造的协作流程是：第一台先拿起一个水杯，第二台接手后放进水槽。'] };
    }
    return null;
  }
  if (!hasTwoRobotIntent(payload.text) || goal.type !== 'two_robot_handoff_to_sink' || goal.objectCount !== 1
    || plan.taskClass !== 'PickPlaceCounterToSink' || !goal.objectQuote.trim() || !payload.text.includes(goal.objectQuote)
    || !goal.collaborationQuote.trim() || !payload.text.includes(goal.collaborationQuote)
    || !goal.destinationQuote.trim() || !payload.text.includes(goal.destinationQuote))
    throw fail(422, 'CONSTRUCTION_TEAM_GOAL_INVALID', '双机器人协作目标没有绑定到用户原话或当前原生能力。');
  if (!/(?:水杯|杯子|\bcup\b)/i.test(goal.objectQuote)
    || !/(?:水槽|\bsink\b)/i.test(goal.destinationQuote)
    || [...payload.text.matchAll(/([\d零〇一二两三四五六七八九十]+)\s*(?:个|只)?\s*(?:水杯|杯子)|\b(\d+|one|two|three|four|five)\s+(?:drinking\s+)?cups?\b/gi)]
      .some(m => !['1', '一', '一个', '1个', 'one'].includes((m[1] || m[2] || '').toLowerCase())))
    throw fail(422, 'CONSTRUCTION_TEAM_GOAL_INVALID', '当前原生双机器人流程只支持一个水杯经交接后放入水槽。');
  return null;
}

export function verifyTeamGoalEvidence(construction, evidence, admission) {
  const goal = construction.teamGoal;
  const runtime = admission?.construction?.robotCount === 2
    && Array.isArray(admission?.robotSources) && admission.robotSources.length === 2;
  if (!goal || !runtime || evidence?.schemaVersion !== 'robocasa-two-robot-handoff-goal/1'
    || evidence.objectCount !== 1 || evidence.object?.category !== 'cup' && evidence.object?.category !== 'glass_cup'
    || !evidence.object?.modelPath || !admission.dependencies.some(d => d.kind === 'object'
      && d.reference.resourceId && evidence.object.sourceSha256 === admission.sourceFiles.find(f => f.path === evidence.object.modelPath)?.sha256)
    || !evidence.destination?.instance || evidence.destination.kind !== 'fixture'
    || !admission.components.some(c => c.kind === 'fixture' && c.instance === evidence.destination.instance)
    || evidence.robotRoles?.giver !== 'robot0' || evidence.robotRoles?.receiver !== 'robot1'
    || evidence.stages?.join(',') !== 'giver_grasps,receiver_takes_handoff,receiver_places_and_releases'
    || evidence.initialStage !== 0 || evidence.initialSuccess !== false
    || !/^[a-f0-9]{64}$/.test(evidence.runtimeSha256 || '')
    || evidence.executionValidation !== 'not_performed') throw fail(409, 'CONSTRUCTION_PACKAGE_CHANGED', '双机器人任务的资产、阶段或来源证据与已保存内容不一致。');
}

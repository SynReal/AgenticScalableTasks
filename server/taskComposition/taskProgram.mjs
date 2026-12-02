import { compositionDigest } from './contracts.mjs';
import { validateSchema } from './schemaValidator.mjs';
import { compositionCatalogError as fail } from './catalogDescriptions.mjs';
import capabilities from './taskProgramCapabilities.json' with { type: 'json' };

const object = properties => ({ type: 'object', properties, required: Object.keys(properties), additionalProperties: false });
const text = { type: 'string', minLength: 1, maxLength: 500 };
const id = { type: 'string', pattern: '^[a-z][a-z0-9_]{0,31}$' };
const array = (items, minItems, maxItems) => ({ type: 'array', items, minItems, maxItems });
export const TASK_PROGRAM_CAPABILITIES = capabilities;
export const PROGRAM_VERSION = capabilities.programVersions.at(-1);
export const PROGRAM_FIXTURES = Object.keys(capabilities.fixtures);
const LEGACY_PROGRAM_CAPABILITIES = new Map([
  ['synreal-task-program/2', { digest: 'fe0760e87e9f8ac1286423511ebbc6dc8adb95f6c31ea36f38df1ea0baa23d86', sha256: '238784b9346e1982f04f0407d836da56f1320985bee9449dc929bfcece1eabeb' }],
]);
// v1 and v3 packages were also built with the pre-floor registry.
const PRE_FLOOR_DIGEST = '5da359486c5b46e4f10b30145232afb0499c84bcc90f0ee35534a38ad2c5d955';
const PRE_FLOOR_SHA256 = 'fab8a4bb71e90c60e9a4957a525849602b61e5d66200db1752a8e8df2ee7d5cb';
const predicate = { anyOf: Object.entries(capabilities.predicates).map(([op, definition]) =>
  object({ op: { enum: [op] }, ...Object.fromEntries(definition.refs.map(ref => [ref, id])) })) };
export const taskProgramSchema = object({
  schemaVersion: { enum: capabilities.programVersions }, name: text,
  robots: array(object({ id, model: { enum: ['PandaOmron'] }, role: text }), 1, 2),
  fixtures: array(object({ id, type: { enum: PROGRAM_FIXTURES }, initialState: { enum: ['default', 'open', 'closed', 'on', 'off'] } }), 1, 6),
  objects: array(object({ id, category: { type: 'string', pattern: '^[a-z][a-z0-9_]{0,63}$' }, startFixture: id }), 0, 8),
  stages: array(object({ id, description: text, all: array(predicate, 1, 24) }), 0, 16),
  final: array(predicate, 1, 32),
  evidence: array(object({ turn: { type: 'integer', minimum: 0 }, quote: text,
    refs: array({ type: 'string', minLength: 1, maxLength: 32 }, 1, 16) }), 1, 40),
});
export const nullableTaskProgramSchema = { anyOf: [{ type: 'null' }, taskProgramSchema] };

// The model authors a bounded program, never Python imports, paths or expressions.
// Category existence is only a planning gate: the native sampler and source
// admission still prove the exact selected assets and current permissions.
export function taskProgramIssues(program, { payload, vocabulary } = {}) {
  const schema = validateSchema(taskProgramSchema, program);
  if (!schema.valid) return schema.errors.map(e => `${e.path}: ${e.message}`);
  const issues = [], ids = new Set();
  for (const entry of [...program.robots, ...program.fixtures, ...program.objects, ...program.stages]) {
    if (ids.has(entry.id) || entry.id === 'final') issues.push(`重复或保留的标识 ${entry.id}`);
    ids.add(entry.id);
  }
  const fixtures = new Map(program.fixtures.map(f => [f.id, f]));
  const robots = new Set(program.robots.map(r => r.id)), objects = new Set(program.objects.map(o => o.id));
  const version = Number(program.schemaVersion.split('/').at(-1));
  const floorAvailable = version >= capabilities.sceneStarts.floor.since;
  if (!floorAvailable && !fixtures.size) issues.push('旧版任务程序必须声明夹具');
  if (floorAvailable && ids.has('floor')) issues.push('floor 是场景地面保留标识，不需要声明');
  for (const fixture of program.fixtures) {
    if (!capabilities.fixtures[fixture.type].initialStates.includes(fixture.initialState)) issues.push(`${fixture.id} 不支持初始状态 ${fixture.initialState}`);
    if (version < 2 && ['on', 'off'].includes(fixture.initialState)) issues.push('水龙头状态需要任务程序版本 2');
  }
  for (const item of program.objects) {
    if (!fixtures.has(item.startFixture) && !(floorAvailable && item.startFixture === 'floor'))
      issues.push(`${item.id} 的初始夹具不存在，地面起点请使用版本 4 的 startFixture=floor`);
    if (vocabulary && !vocabulary.some(v => v.kind === 'object' && v.category === item.category))
      issues.push(`现有资源目录中没有物体类别 ${item.category}`);
  }
  const uses = new Set();
  for (const [label, predicates] of [...program.stages.map(s => [s.id, s.all]), ['final', program.final]]) {
    const seen = new Set();
    for (const p of predicates) {
      const definition = capabilities.predicates[p.op];
      if (p.object && !objects.has(p.object)) issues.push(`${label}: 未定义物体 ${p.object}`);
      if (p.robot && !robots.has(p.robot)) issues.push(`${label}: 未定义机器人 ${p.robot}`);
      if (p.fixture && !fixtures.has(p.fixture)) issues.push(`${label}: 未定义夹具 ${p.fixture}`);
      if (definition.since > version) issues.push(`${p.op} 需要任务程序版本 ${definition.since}`);
      if (p.fixture && !definition.fixtures.includes(fixtures.get(p.fixture)?.type)) issues.push(`${label}: 夹具不支持 ${p.op}`);
      for (const inverse of definition.conflicts)
        if (seen.has(compositionDigest({ ...p, op: inverse }))) issues.push(`${label}: 同时条件互相矛盾`);
      seen.add(compositionDigest(p));
      for (const key of ['robot', 'object', 'fixture']) if (p[key]) uses.add(p[key]);
    }
  }
  if (version >= 2) {
    for (const fixture of program.fixtures) {
      if (program.stages.flatMap(s => s.all).concat(program.final).some(p => ['water_on', 'water_off'].includes(p.op) && p.fixture === fixture.id)
        && !['on', 'off'].includes(fixture.initialState)) issues.push(`${fixture.id} 涉及水龙头操作，必须明确初始 on/off 状态`);
    }
    // Every INTERMEDIATE placement must also include release, even when the
    // final goal is held in hand. Otherwise continuous holding bypasses put-down.
    for (const [index, stage] of program.stages.entries()) for (const p of stage.all.filter(p => ['inside', 'on'].includes(p.op))) {
      const actors = new Set(program.stages.slice(0, index).flatMap(s => s.all).filter(q => q.op === 'grasped' && q.object === p.object).map(q => q.robot));
      if (stage.all.some(q => q.op === 'grasped' && q.object === p.object)
        || !actors.size && program.objects.find(o => o.id === p.object)?.startFixture === p.fixture) continue;
      if (!actors.size) issues.push(`${stage.id}: 放置 ${p.object} 前必须有抓取阶段`);
      for (const robot of actors) if (!stage.all.some(q => q.op === 'released' && q.object === p.object && q.robot === robot))
        issues.push(`${stage.id}: 放置 ${p.object} 时缺少 ${robot} 的松手条件`);
    }
  }
  if (version < 3 && [...program.stages.flatMap(s => s.all), ...program.final].some(p => ['opened_by', 'closed_by'].includes(p.op)))
    issues.push('开关门机器人归因条件需要任务程序版本 3');
  for (const [index, stage] of program.stages.entries()) for (const p of stage.all.filter(p => ['opened_by', 'closed_by'].includes(p.op))) {
    const stateOp = p.op === 'opened_by' ? 'open' : 'closed';
    const startState = p.op === 'opened_by' ? 'closed' : 'open';
    if (!stage.all.some(q => q.op === stateOp && q.fixture === p.fixture))
      issues.push(`${stage.id}: ${p.op} 必须与同一夹具的 ${stateOp} 条件同时验证`);
    if (program.fixtures.find(f => f.id === p.fixture)?.initialState !== startState
      && !program.stages.slice(0, index).some(previous => previous.all.some(q => q.op === startState && q.fixture === p.fixture)))
      issues.push(`${stage.id}: ${p.op} 前必须先验证该夹具处于 ${startState} 状态`);
    if (program.final.some(q => q.op === p.op && q.fixture === p.fixture && q.robot === p.robot))
      issues.push(`${stage.id}: ${p.op} 是有序事件，不能作为最终静态条件`);
  }
  for (const item of program.objects) {
    const placement = program.final.find(p => p.object === item.id && ['inside', 'on', 'grasped'].includes(p.op));
    if (!placement)
      issues.push(`${item.id} 缺少最终位置或抓取条件`);
    if (placement && ['inside', 'on'].includes(placement.op)) {
      const actors = new Set(program.stages.flatMap(stage => stage.all)
        .filter(p => p.op === 'grasped' && p.object === item.id).map(p => p.robot));
      if (!actors.size) issues.push(`${item.id} 放置任务缺少此前抓取该物体的机器人阶段`);
      for (const robot of actors) if (!program.final.some(p => p.op === 'released' && p.object === item.id && p.robot === robot))
        issues.push(`${item.id} 放置后缺少实际抓取者 ${robot} 的松手条件`);
    }
    for (const release of program.final.filter(p => p.op === 'released' && p.object === item.id))
      if (!program.stages.some(stage => stage.all.some(p => p.op === 'grasped' && p.object === item.id && p.robot === release.robot)))
        issues.push(`${item.id} 的 ${release.robot} 松手条件没有此前抓取证据`);
  }
  if (robots.size > 1) for (const robot of robots) {
    if (![...program.stages.flatMap(s => s.all), ...program.final].some(p => p.robot === robot && ['grasped', 'opened_by', 'closed_by'].includes(p.op)))
      issues.push(`${robot} 缺少可观察的抓取或夹具操作条件，不能仅凭出现在场景中称为协作`);
  }
  const validRefs = new Set([...ids, 'final']);
  for (const e of program.evidence) {
    const source = payload?.dialogue?.[e.turn]?.user ?? (e.turn === 0 ? payload?.text : undefined);
    if (payload && (!source || !source.includes(e.quote))) issues.push('需求证据必须引用用户的原话');
    const invalidRefs = [...new Set(e.refs.filter(ref => !validRefs.has(ref)))];
    if (invalidRefs.length) issues.push('需求证据引用了未定义的程序标识：' + invalidRefs.join('、'));
  }
  return [...new Set(issues)];
}

export function assertTaskProgram(program, options) {
  const issues = taskProgramIssues(program, options);
  if (issues.length) throw fail(422, 'TASK_PROGRAM_INVALID', issues.join('；'));
  return program;
}

export function verifyTaskProgramEvidence(construction, evidence, admission, source = {}) {
  const program = construction.taskProgram;
  const bad = () => fail(409, 'CONSTRUCTION_PACKAGE_CHANGED', '任务程序、原生绑定或校验结果发生变化。');
  const payload = source.dialogue?.length
    ? { text: source.text, dialogue: source.dialogue.map(user => ({ user })) }
    : { text: source.text };
  assertTaskProgram(program, payload.text ? { payload } : undefined);
  if (!['synreal-task-program-evidence/1', 'synreal-task-program-evidence/2', 'synreal-task-program-evidence/3'].includes(evidence?.schemaVersion)
    || Number(program.schemaVersion.split('/').at(-1)) >= 3 && evidence.schemaVersion !== 'synreal-task-program-evidence/3'
    || compositionDigest(evidence.program) !== compositionDigest(program)
    || evidence.programDigest !== compositionDigest(program)
    || construction.robotCount !== program.robots.length || admission.construction.robotCount !== program.robots.length
    || program.robots.length === 2 && admission.robotSources?.length !== 2
    || evidence.initialSuccess !== false || !Number.isSafeInteger(evidence.initialStage)
    || evidence.initialStage < 0 || evidence.initialStage > program.stages.length
    || evidence.validation?.nativeBindings !== 'passed' || evidence.validation?.monitorCases !== 'passed'
    || evidence.executionValidation !== 'not_performed'
    || !/^[a-f0-9]{64}$/.test(evidence.runtimeSha256 || '')
    || (program.robots.length === 2) !== /^[a-f0-9]{64}$/.test(evidence.twoRobotRuntimeSha256 || '')
    || !/^[a-f0-9]{64}$/.test(evidence.programArtifactSha256 || '')
    || !/^[a-f0-9]{64}$/.test(evidence.compiledSha256 || '')
    || evidence.objects?.length !== program.objects.length || evidence.fixtures?.length !== program.fixtures.length) throw bad();
  for (const object of program.objects) {
    const binding = evidence.objects.find(o => o.id === object.id);
    const component = admission.components.find(c => c.kind === 'object' && c.instance === object.id);
    if (!binding || !component || binding.category !== object.category || component.category !== object.category
      || binding.modelPath !== component.modelPath
      || binding.sourceSha256 !== admission.sourceFiles.find(f => f.path === binding.modelPath)?.sha256) throw bad();
    if (evidence.schemaVersion !== 'synreal-task-program-evidence/1'
      && (binding.startFixture !== object.startFixture || binding.initialPlacement !== true)) throw bad();
    if (program.schemaVersion === 'synreal-task-program/4' && object.startFixture === 'floor') {
      const support = binding.floorSupport;
      if (!support || typeof support.geom !== 'string' || !support.geom
        || !admission.components.some(c => c.kind === 'fixture' && c.instance === support.instance
          && c.nativeClass === 'robocasa.models.fixtures.others.Floor')
        || !Array.isArray(support.contactPosition) || support.contactPosition.length !== 3
        || !support.contactPosition.every(Number.isFinite)) throw bad();
    }
  }
  for (const fixture of program.fixtures) {
    const binding = evidence.fixtures.find(f => f.id === fixture.id);
    if (!binding || binding.type !== fixture.type || !admission.components.some(c => c.kind === 'fixture' && c.instance === binding.instance)) throw bad();
    if (evidence.schemaVersion !== 'synreal-task-program-evidence/1'
      && (binding.initialState !== fixture.initialState || binding.initialStateVerified !== true)) throw bad();
    if (evidence.schemaVersion === 'synreal-task-program-evidence/3' && ['on', 'off'].includes(fixture.initialState)
      && (binding.waterState !== (fixture.initialState === 'on') || !binding.waterJoint)) throw bad();
  }
  if (evidence.schemaVersion === 'synreal-task-program-evidence/3') {
    const expectedCapabilities = LEGACY_PROGRAM_CAPABILITIES.get(program.schemaVersion);
    const registryMatches = evidence.capabilitiesDigest === compositionDigest(capabilities)
      || expectedCapabilities && evidence.capabilitiesDigest === expectedCapabilities.digest && evidence.capabilitiesSha256 === expectedCapabilities.sha256
      || ['synreal-task-program/1','synreal-task-program/3'].includes(program.schemaVersion)
        && evidence.capabilitiesDigest === PRE_FLOOR_DIGEST && evidence.capabilitiesSha256 === PRE_FLOOR_SHA256;
    if (evidence.capabilities?.schemaVersion !== 'synreal-task-program-capabilities/1'
      || evidence.capabilitiesDigest !== compositionDigest(evidence.capabilities)
      || !/^[a-f0-9]{64}$/.test(evidence.capabilitiesSha256 || '') || !registryMatches) throw bad();
  }
  if (evidence.initialObservations?.length !== [...program.stages.flatMap(s => s.all), ...program.final].length
    || evidence.initialObservations.some(value => typeof value !== 'boolean')
    || evidence.monitorCases?.scope !== 'boolean-monitor-only'
    || evidence.validation?.physicalFeasibility !== 'not_performed') throw bad();
}

export const TASK_PROGRAM_PROMPT = `
GENERAL TASK AUTHORING overrides the single-official-goal restrictions above when taskProgram is non-null.
Do not force a new goal into an installed class. Author ${PROGRAM_VERSION} using the provided schema.
The authoritative capability registry is: ${JSON.stringify(capabilities)}
taskClass=PickPlaceCounterToSink is ONLY the verified kitchen construction base for programs, NOT their success semantics.
Set objectGoal/teamGoal=null and diversityRoles=[] for programs. Preserve targetConstraints and scene exclusions; unsupported combinations remain unresolved.
Choose exact object categories from assetVocabulary (cup may be glass_cup), 0-8 individually named instances, 1-2 PandaOmron robots.
Furniture fixtures are uniquely bound in the native scene. Objects start on/in a declared fixture or on the built-in kitchen floor.
For “把地上的苹果捡起来放进水槽”, set the apple's startFixture to the literal "floor" and declare only a sink fixture.
Do not declare a floor fixture, substitute a counter, use a stock counter-to-sink recipe, or use floor as an evidence ref.
Use a grasped stage followed by final inside(sink) + released for the floor-to-sink example.
Program names/descriptions/robot roles are human-readable. Ordered stages each require ALL predicates simultaneously;
final predicates must ALL hold at completion. Stages persist progress but final conditions are checked again, not latched.
Primitives: inside/outside = full containment/full separation from all container regions; on = counter support contact;
grasped/released = specified robot and object; open/closed = fixture door state;
water_on/water_off = the SINK's faucet state. A sink fixture represents both basin and faucet; never invent a separate faucet fixture.
For water operations set sink.initialState=off before turning on, or on before turning off, unless user specifies otherwise.
Use stages=[] for unordered goals. Use successive grasped stages for each required robot;
for a handoff include overlap of both grasps then receiver grasp + giver release, so later independent pickup cannot count.
For parallel collaboration use both grasps in one stage. Every intermediate or final placement needs a prior grasped stage;
include released in EACH intermediate placement stage, even if the final goal is to hold the object again.
The fixed teamGoal=two_robot_handoff_to_sink extension is only one supported example; it does NOT restrict taskProgram.
For "创建一个任务，要求是一个机器人打开冰箱，另一个机器人把苹果放到水槽", author two PandaOmron robots:
robot0 opens the fridge and robot1 takes the apple and places it in the sink. Bind apple1 initially inside fridge1,
fridge1.initialState=closed, and sink1.initialState=default. Ordered stages are open(fridge1)+opened_by(fridge1,robot0),
grasped(apple1,robot1), then inside(apple1,sink1)+released(apple1,robot1); final requires inside+released.
Set objectGoal=teamGoal=null and taskClass=PickPlaceCounterToSink. Use exact user evidence and retain all requested conditions.
Other combinations must be checked against the authoritative registry, not rejected because they differ from the fixed handoff.
For putting into a container then taking out, use inside+released, subsequent grasped+outside, and final grasped+outside
when the user wants to finish holding it. For returning to a counter, retain the extraction stage then final on+released.
For turn-on then turn-off, create distinct ordered water_on and water_off stages and retain water_off in final.
For repeated cycles explicitly repeat stages; do not compress them into a single final state. Keep concurrent requirements
(e.g. object remains inside while water flows) in the same stage. No fluid simulation or cleanliness is implied by faucet state.
Final released conditions are required only for robots that previously grasped that object;
do not declare unrelated robots as releasing it. Closing a drawer after placement needs an ordered inside stage and a final inside+closed+released condition.
Ask whether a container must be closed if that changes the desired finish and the user has not specified it; do not invent this requirement.
Evidence must quote USER turns and point to exact IDs declared in robots, fixtures, objects or stages, or the literal final. Refs are IDs, not field names, property paths, fixture types, predicate names or informal labels. When repairing a program, use the validator's issues list to replace invalid refs with exact declared IDs supported by the quoted user requirement. Preserve corrections and all other requirements.
Default unspecified placement is a counter; default robot is PandaOmron. Never silently approximate an explicit model, location, size, color,
robot type, physical process or negative constraint.
An ordinary single-robot instruction to open/close a container is supported by the fixture state predicates;
do not reject it or ask the user to relax it as an actor-attribution problem. In multi-robot tasks, use opened_by/closed_by
with the matching open/closed predicate in the same ordered stage when the user assigns a door operation to a robot.
These event predicates require that robot's collision geometry to contact the moving fixture door while its native joint
moves from the corresponding initial state; robot presence, proximity or another robot opening it never counts.
Every robot must have an explicit grasp or attributed fixture operation if the request describes it as a participant.
Opening a container before removing its contents requires initialState=closed and an ordered open stage;
the object starts inside that container. Retain later placement/release and requested final closed states.
If primitives, assets or physical capabilities are missing, return taskProgram=null and precise unresolved questions/capability gaps.
Do not ask the user to delete steps, weaken the final goal or accept a simplified substitute to hide missing implementation.
Ask only about actual user ambiguity. Missing capabilities and native errors must be explained as system limitations with requirements retained.
Use this program for new combinations and multiple-object/robot goals beyond the fixed extensions; ordinary unchanged official goals may keep taskProgram=null.
Only construct a draft; native binding and monitor tests are NOT evidence of policy execution or physical reachability.
`;

export const TASK_PROGRAM_AGENT_GUIDANCE = `当前任务程序能力以注册表为准：${JSON.stringify(capabilities)}。
“地上 / 地面 / 地板上”的物体起点可直接写为 startFixture=floor，用通用任务程序保留这个起点；不要换成台面。
水龙头开关由 sink 的 water_on/water_off 表示；取出容器用 outside，不能只用抓住或 inside 的反面。
可以组合先放入并松手、开水、关水、再抓取并完整取出，以及多次往返或开关。
需要用户决定最终拿在手里还是放在哪里时反问；能力不足和原生报错不要求用户删步骤或降低要求。
用户明确要求创建且关键条件已明确时调用构造工具核验，不能凭旧对话中的失败结论宣称不支持。
始终保留所有步骤、对象、顺序和最终条件；水开关只证明原生状态，不证明清洁度、液体体积或策略执行。`;

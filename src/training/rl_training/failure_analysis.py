"""Read-only feasibility evidence and conservative failure attribution.

No trajectories, task mutations, success-predicate evaluation or model calls.
An outer-bound / object-size warning is not a proof of task impossibility.
"""
import itertools
import ast
import inspect
import textwrap
import json
import os
import time
from collections import Counter

import mujoco
import numpy as np

from .execution_trace import error_evidence


def _descendants(model, root):
    result = {root}
    for i in range(root+1, model.nbody):
        if int(model.body_parentid[i]) in result:
            result.add(i)
    return result


def _extent(model, geom):
    """Local geometry bounding box; mesh vertices are used, never geom_size as mesh extents."""
    kind, size = int(model.geom_type[geom]), model.geom_size[geom]
    if kind == int(mujoco.mjtGeom.mjGEOM_MESH):
        mesh = int(model.geom_dataid[geom])
        start, count = int(model.mesh_vertadr[mesh]), int(model.mesh_vertnum[mesh])
        vertices = model.mesh_vert[start:start+count]
        return (vertices.min(axis=0), vertices.max(axis=0)) if count else None
    if kind in (int(mujoco.mjtGeom.mjGEOM_BOX), int(mujoco.mjtGeom.mjGEOM_ELLIPSOID)):
        return -size, size
    if kind == int(mujoco.mjtGeom.mjGEOM_SPHERE):
        extent = np.repeat(size[0],3)
    elif kind in (int(mujoco.mjtGeom.mjGEOM_CAPSULE), int(mujoco.mjtGeom.mjGEOM_CYLINDER)):
        extent = np.array([size[0],size[0],size[1]+(size[0] if kind==int(mujoco.mjtGeom.mjGEOM_CAPSULE) else 0)])
    else:
        return None
    return -extent, extent


def _object_bounds(model, data, root, geoms):
    rotation = data.xmat[root].reshape(3,3)
    points = []
    for geom in geoms:
        bounds = _extent(model, geom)
        if bounds is None:
            continue
        corners = np.array(list(itertools.product(*zip(*bounds))))
        world = corners @ data.geom_xmat[geom].reshape(3,3).T + data.geom_xpos[geom]
        points.extend((world-data.xpos[root]) @ rotation)
    if not points:
        return None
    points = np.asarray(points)
    return (points.max(axis=0)-points.min(axis=0)).tolist()


def _gripper_span(model, data, robot):
    """Conservative pad-to-pad outer span upper bound over native finger joint limits.

    This is deliberately not the current half-opening telemetry. Scratch FK
    leaves all live state and native task flags unchanged.
    """
    addresses = list(robot._ref_gripper_joint_pos_indexes['right'])
    joints = [i for i in range(model.njnt) if int(model.jnt_qposadr[i]) in addresses]
    if len(joints) != 2 or any(int(model.jnt_type[i]) != int(mujoco.mjtJoint.mjJNT_SLIDE)
                             or not model.jnt_limited[i] for i in joints):
        return {'available':False, 'reason':'Only measured two-slide parallel grippers are supported'}
    pad_groups = []
    for side in ('left_fingerpad', 'right_fingerpad'):
        names = robot.gripper['right'].important_geoms.get(side, [])
        if isinstance(names,str):names=[names]
        ids = [int(model.geom(name).id) for name in names]
        if not ids:return {'available':False,'reason':'Native fingerpad geometry is unavailable'}
        pad_groups.append(ids)
    scratch = mujoco.MjData(model)
    scratch.qpos[:] = data.qpos
    maximum, inner_gap = 0., None
    for positions in itertools.product(*(model.jnt_range[j] for j in joints)):
        for joint, value in zip(joints,positions):scratch.qpos[model.jnt_qposadr[joint]]=value
        mujoco.mj_kinematics(model,scratch)
        maximum = max(maximum, max(float(np.linalg.norm(scratch.geom_xpos[a]-scratch.geom_xpos[b])
                                        + model.geom_rbound[a]+model.geom_rbound[b])
                                   for a in pad_groups[0] for b in pad_groups[1]))
        if len(pad_groups[0])==len(pad_groups[1])==1:
            a,b=pad_groups[0][0],pad_groups[1][0]
            if all(int(model.geom_type[g])==int(mujoco.mjtGeom.mjGEOM_BOX) for g in (a,b)):
                delta=scratch.geom_xpos[b]-scratch.geom_xpos[a]
                distance=float(np.linalg.norm(delta))
                if distance>1e-9:
                    axis=delta/distance
                    half=[float(np.abs(scratch.geom_xmat[g].reshape(3,3).T@axis)@model.geom_size[g]) for g in (a,b)]
                    inner_gap=max(inner_gap or 0.,distance-sum(half),0.)
    return {'available':True, 'padOuterSpanUpperM':maximum,
            'maxPadInnerGapM':inner_gap,
            'method':'native finger slide limits + scratch FK + pad bounding radii',
            'note':'Conservative upper span, not certified usable opening; partial/handle grasps may differ',
            'fingerJointRangesM':model.jnt_range[joints].tolist()}


def measure_feasibility(env, state):
    """Snapshot original-reset task references and conservative reach/grasp limits once."""
    model = getattr(env.sim.model,'_model',env.sim.model)
    data = getattr(env.sim.data,'_data',env.sim.data)
    robot = env.robots[0]
    arm = robot.composite_controller.part_controllers['right']
    arm_joints = {int(i) for i in arm.joint_index}
    site = int(robot.eef_site_id['right'])
    chain, body = [], int(model.site_bodyid[site])
    while body:
        chain.append(body);body=int(model.body_parentid[body])
    controlled = [b for b in chain if any(int(model.jnt_bodyid[j])==b for j in arm_joints)]
    if not controlled:raise ValueError('Native arm chain unavailable')
    base = int(model.body_parentid[controlled[-1]])
    chain = chain[:chain.index(controlled[-1])+1]
    reach = float(np.linalg.norm(model.site_pos[site]))
    for body in chain:
        reach += float(np.linalg.norm(model.body_pos[body]))
        for j in range(model.njnt):
            if int(model.jnt_bodyid[j]) != body:continue
            if int(model.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_HINGE):
                reach += 2*float(np.linalg.norm(model.jnt_pos[j]))
            elif int(model.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_SLIDE):
                if j in arm_joints:
                    if not model.jnt_limited[j]:raise ValueError('Unbounded controlled slide reach')
                    reach += float(np.max(np.abs(model.jnt_range[j])))
                else:reach += abs(float(data.qpos[model.jnt_qposadr[j]]))
            else:raise ValueError('Unsupported moving joint in arm reach bound')
    gripper_bodies = {int(model.jnt_bodyid[j]) for j in range(model.njnt)
                      if int(model.jnt_qposadr[j]) in robot._ref_gripper_joint_pos_indexes['right']}
    finger_ids = [g for g in range(model.ngeom) if int(model.geom_bodyid[g]) in gripper_bodies
                  and bool(model.geom_contype[g] or model.geom_conaffinity[g])]
    # Include extra possible finger slide travel, keeping the reach bound an
    # overestimate even when pads were closed at initialization.
    finger_travel = sum(float(np.ptp(model.jnt_range[j])) for j in range(model.njnt)
                        if int(model.jnt_bodyid[j]) in gripper_bodies and model.jnt_limited[j])
    hand_radius = max((float(np.linalg.norm(data.geom_xpos[g]-data.site_xpos[site])+model.geom_rbound[g])
                       for g in finger_ids),default=0.) + finger_travel
    reach += hand_radius
    ancestors, b = set(),base
    while b:ancestors.add(b);b=int(model.body_parentid[b])
    movable_base = any(int(model.jnt_bodyid[j]) in ancestors for j in range(model.njnt))
    base_enabled = bool(state.get('control',{}).get('mobile_base_available'))
    result = {'schemaVersion':1,'scope':'original_reset','available':True,
              'gripper':_gripper_span(model,data,robot),
              'reach':{'originWorld':data.xpos[base].tolist(),'outerRadiusM':reach,
                       'basePhysicallyMovable':movable_base,'baseControlEnabled':base_enabled,
                       'method':'triangle-inequality kinematic chain + pad outer bound; not IK'},
              'objects':[],'limitations':[
                  'Task references may include optional objects or distractors; required interaction is not automatically proven.',
                  'Whole-object bounds do not exclude thin handles, local grasps, reorientation, pushing or tool use.',
                  'Inside the reach bound does not prove reachability; failed IK does not prove impossibility.']}
    semantics = state.get('task_semantics') or getattr(env,'predicate_bindings',{})
    objects = semantics.get('objects',{})
    fixtures = semantics.get('fixtures',{})
    references = {**fixtures,**objects}
    fixture_roots = {f.name:f.root_body for f in getattr(env,'fixtures',{}).values()
                     if hasattr(f,'name') and hasattr(f,'root_body')}
    # A task can contain irrelevant distractors. Only explicit native-predicate
    # references can influence a task-design suspicion; others are measurements
    # only. Even an OR predicate reference is not proof the object is required.
    referenced_keys=set()
    try:
        predicate=inspect.getsource(type(getattr(env,'native',env))._check_success)
        tree=ast.parse(textwrap.dedent(predicate))
        mentioned={n.value for n in ast.walk(tree) if isinstance(n,ast.Constant) and isinstance(n.value,str)}
        mentioned.update(n.attr for n in ast.walk(tree) if isinstance(n,ast.Attribute)
                         and isinstance(n.value,ast.Name) and n.value.id=='self')
        referenced_keys=mentioned & set(references)
    except (OSError,TypeError,AttributeError,SyntaxError):pass
    for name in dict.fromkeys(references.values()):
        body_name = fixture_roots.get(name,name)
        try:root = int(model.body(body_name).id)
        except KeyError:
            result.setdefault('unresolvedReferences',[]).append(name)
            continue
        descendants = _descendants(model,root)
        geoms = [g for g in range(model.ngeom) if int(model.geom_bodyid[g]) in descendants
                 and bool(model.geom_contype[g] or model.geom_conaffinity[g])]
        if not geoms:continue
        closest = min(max(0.,float(np.linalg.norm(data.geom_xpos[g]-data.xpos[base])-model.geom_rbound[g])) for g in geoms)
        size = _object_bounds(model,data,root,geoms)
        span = result['gripper'].get('maxPadInnerGapM')
        if span is None:span=result['gripper'].get('padOuterSpanUpperM')
        result['objects'].append({'body':body_name,'semanticReference':name,'collisionGeomCount':len(geoms),
            'entityKind':'object' if name in objects.values() else 'fixture',
            'predicateReferenced':any(key in referenced_keys and value==name for key,value in references.items()),
            'bodyAlignedBoundsSizeM':size,'closestCollisionLowerBoundM':closest,
            'outsideCurrentArmOuterBound':closest>reach+1e-6,
            'wholeBodySpanWarning':bool(name in objects.values() and size and span and min(size)>span+1e-6)})
    return result


def diagnose_failure(receipt, measurements=None):
    """Return scoped attribution; never change the episode's original outcome."""
    status = receipt.get('status') or receipt.get('taskStatus')
    recording_error = (receipt.get('recording') or {}).get('exportError')
    if receipt.get('accepted') and not recording_error:return None
    report = {'schemaVersion':1,'runId':receipt.get('id'),'taskId':receipt.get('taskId'),
              'generatedAtUnix':time.time(),'method':'native-evidence-rules/1',
              'category':'undetermined','certainty':'insufficient_evidence',
              'summary':'现有证据不足以区分任务设计与 Agent 能力问题。',
              'feasibility':'unknown','evidence':[],'checks':[],
              'limitations':list((measurements or {}).get('limitations',[])),
              'recommendations':[],'observedFailure':{
                  'phase':(receipt.get('failureDetail') or {}).get('phase',receipt.get('phase')),
                  'step':receipt.get('steps'),'reason':receipt.get('error') or receipt.get('reason') or recording_error}}
    if status in ('cancelled','interrupted'):
        report.update(category='not_assessed',certainty='not_assessed',feasibility='not_assessed',
                      summary='本次运行被取消或中断，不据此判断任务设计或 Agent 能力。')
        return report
    candidates = receipt.get('candidateEvents') or []
    witness = next((c for c in candidates if c.get('passed') and not c.get('partial')
                    and not c.get('probeOnly') and c.get('nativeSuccess')
                    and c.get('successHoldSteps',0)>=20),None)
    if witness:
        report['feasibility']='demonstrated'
        report['evidence'].append({'kind':'complete_native_dry_run','source':'result.json:candidateEvents',
            'planner':witness.get('planner'),'modelCall':witness.get('modelCall'),
            'planningRound':witness.get('planningRound'),
            'scope':'该次规划起点的完整轨迹；不推广到其它随机初始化'})
    reason = str(receipt.get('error') or receipt.get('reason') or recording_error or '')
    detail = receipt.get('failureDetail') or {}
    observed = detail.get('category') or error_evidence(RuntimeError(reason))['category']
    lower = reason.lower()
    if observed == 'replay_drift' or 'rehearsal replay diverged' in lower:
        report.update(category='runtime',certainty='supported',summary='正式运行或预检复放时，实测状态偏离预检轨迹；该异常不能归因为 Agent 未找到方案。')
        report['evidence'].append({'kind':'rehearsal_replay_drift','source':'result.json:error/failureDetail','detail':reason})
        report['recommendations']=['核对预检与执行的初始状态、逐步控制、仿真调用顺序和偏差自由度。']
    elif detail.get('phase') == 'replaying' or status == 'succeeded' or recording_error:
        report.update(category='runtime',certainty='supported',summary='目标/轨迹执行与数据验收需分开：失败发生在验证或录制链路，不应归为任务不可完成。')
        report['recommendations']=['检查物理回放、录制边界、视觉完整性与具体校验错误。']
    elif 'already successful at initial state' in lower:
        report.update(category='task_design',certainty='supported',summary='初始状态已经满足任务目标，当前配置无法产生有效的完成任务演示。')
    elif observed=='model_api' or 'worker' in lower or detail.get('phase') in ('loading','starting'):
        report.update(category='runtime',certainty='supported',summary='API、环境初始化或执行服务错误；本次不能据此评价任务可行性或 Agent 操作能力。')
        report['recommendations']=['修复报告中的 API/依赖/进程错误后，在同一任务配置重试。']
    elif detail.get('type') in ('TypeError','AttributeError','IndexError','KeyError','FileNotFoundError'):
        report.update(category='runtime',certainty='supported',summary='执行器代码或资源异常；不能把程序错误当作任务不可行或模型控制失败。')
    elif witness and observed in ('collision','tracking','grasp','goal_not_satisfied','budget'):
        report.update(category='agent_capability',certainty='supported',summary='同次规划已有合法完整 dry-run；本次主要暴露执行/纠错鲁棒性不足，而非已证实的任务不可行。')
        report['recommendations']=['检查 dry-run 与实际执行的偏差、接触稳定性和恢复策略。']
    else:
        physical_errors = [str(c.get('error','')) for c in candidates if c.get('passed') is False]
        counts = Counter(error_evidence(RuntimeError(e))['category'] for e in physical_errors)
        if counts:report['evidence'].append({'kind':'candidate_failures','counts':dict(counts),'source':'result.json:candidateEvents'})
        if observed in ('collision','tracking','grasp','goal_not_satisfied','budget') or physical_errors:
            report.update(category='agent_capability',certainty='suspected',
                summary='本次 Agent 未找到或未执行成功的合法方案；这是能力不足的迹象，但尚未证明任务本身可行。')
            report['recommendations']=['依据失败阶段改进抓取/避障/闭环恢复；必要时做独立可行性复核。']
    if measurements and measurements.get('available'):
        report['checks'].append({'kind':'native_reset_measurements','status':'measured','measurements':measurements})
        constraints=[]
        reach=measurements.get('reach',{})
        for item in measurements.get('objects',[]):
            if not item.get('predicateReferenced'):
                continue
            if item.get('outsideCurrentArmOuterBound'):
                moving=reach.get('basePhysicallyMovable')
                constraints.append({'kind':'reach_limit','body':item['body'],
                    'category':'runtime' if moving else 'task_design',
                    'detail':'超出当前基座位置的保守机械臂接触范围；移动底座可能恢复可达性。' if moving else '超出固定基座的保守机械臂接触范围。',
                    'distanceLowerM':item.get('closestCollisionLowerBoundM'),'reachUpperM':reach.get('outerRadiusM'),
                    'baseControlEnabled':reach.get('baseControlEnabled')})
            if item.get('wholeBodySpanWarning'):
                constraints.append({'kind':'grasp_span','body':item['body'],'category':'task_design',
                    'detail':'整体几何尺寸大于测量夹持跨度；必须复核局部/把手抓取、换向抓取和目标必要性。',
                    'objectBoundsM':item.get('bodyAlignedBoundsSizeM'),
                    'gripperMaxInnerGapM':measurements.get('gripper',{}).get('maxPadInnerGapM'),
                    'gripperSpanUpperM':measurements.get('gripper',{}).get('padOuterSpanUpperM')})
        report['evidence'].extend(constraints)
        if constraints and not witness and report['category'] not in ('runtime',) and report['certainty']!='supported':
            culprit=next((c for c in constraints if c['category']=='runtime'),constraints[0])
            report.update(category=culprit['category'],certainty='suspected',feasibility='constraint_suspected',
                summary='测量发现任务/机器人能力约束疑点；需确认该对象是必操作目标并排除替代方案。'
                if culprit['category']=='task_design' else '当前控制器未覆盖所需工作空间；可能是底座/姿态能力限制，不应直接归咎场景设计。')
            report['recommendations']=['核对目标必要性、可抓取部位、可用底座/工具，再决定调整资产尺度、目标或摆放。']
    else:
        report['checks'].append({'kind':'native_reset_measurements','status':'unavailable',
            'reason':(measurements or {}).get('error','旧记录或初始化失败，没有原生测量证据。')})
    report['checks'].append({'kind':'general_goal_consistency','status':'not_proven',
        'reason':'任意 Python 成功谓词/多步骤目标无法由一次失败自动证明无解；不自动改写目标。'})
    if reason:report['evidence'].insert(0,{'kind':'terminal_error','source':'result.json:error/failureDetail',
                                         'category':observed,'reason':reason})
    report['limitations'].append('归因针对这一次运行；suspected 不是任务不可能的证明。')
    return report


def save_failure_report(directory, report):
    path = directory/'failure-report.json'
    temp = path.with_suffix('.json.tmp')
    temp.write_text(json.dumps(report,ensure_ascii=False,allow_nan=False))
    os.replace(temp,path)

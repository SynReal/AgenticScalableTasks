"""Disposable native access probes. No task names, scene edits, tape adoption or success claims."""
from contextlib import contextmanager

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .contact_feedback import ContactFeedback, NATIVE_PREFLIGHT_TRACKING_M
from .continuous_execution import compile_trajectory
from .loaded_release import mark_releases
from .mobile_access import mobile_action, reposition_program
from .motion_harness import screen_free_motion
from .native_task_validation import NativePhysicsGuard, RobotContactViolation
from .planning_checkpoint import capture_checkpoint, restore_checkpoint
from .robot_action_execution import AgentTarget, RoboCasaRuntimeBridge, RobotActionExecutor


def access_tool(tool, command_schema):
    return tool('screen_contact_routes', 'Before manipulating an obstructed object or moving link, compare the current stance '
        'and up to two base commands. Only returns choices that physically approached, contacted the selected collision geom '
        'and withdrew, with reach and singularity evidence. No movement is adopted. Empty base_commands searches nearby stances.',
        {'checkpoint_id':{'type':'string','description':'current, initial or a saved checkpoint'}, 'geom_name':{'type':'string'},
         'mode':{'type':'string','enum':['pinch','touch']}, 'contact_offset_world':{'type':'array','minItems':3,'maxItems':3,
         'items':{'type':'number'},'description':'Pad center offset from selected geom, metres; zero for automatic geometry candidates.'},
         'base_commands':{'type':'array','maxItems':2,'items':{'type':'object','properties':command_schema,
                         'required':list(command_schema),'additionalProperties':False}}})


def unit(v):
    n = np.linalg.norm(v)
    if n < 1e-7:
        raise ValueError('Degenerate tool or target direction')
    return v/n


def arm_evidence(env):
    m,d = env.sim.model._model,env.sim.data._data
    robot=env.robots[0]; site=robot.eef_site_id['right']; arm=robot.composite_controller.part_controllers['right']
    joints=np.asarray(arm.joint_index,dtype=int); dofs=np.asarray(arm.qvel_index,dtype=int)
    jp,jr=np.zeros((3,m.nv)),np.zeros((3,m.nv)); mujoco.mj_jacSite(m,d,jp,jr,site)
    sv=np.linalg.svd(np.vstack((jp[:,dofs],.3*jr[:,dofs])),compute_uv=False)
    ratio=float(sv[-1]/max(sv[0],1e-12)) if len(sv)>=6 else 0.
    points=np.vstack((d.xanchor[joints],d.site_xpos[site])); q=d.qpos[np.asarray(arm.qpos_index,dtype=int)]
    # Triangle inequality for this serial hinge chain, not a collision-free workspace sphere.
    outer=float(np.linalg.norm(np.diff(points,axis=0),axis=1).sum()) if all(m.jnt_type[joints]==mujoco.mjtJoint.mjJNT_HINGE) else None
    limited=joints[m.jnt_limited[joints].astype(bool)]
    margin=(np.abs(m.jnt_range[limited]-d.qpos[m.jnt_qposadr[limited],None]).min() if len(limited) else None)
    return dict(shoulder_world=points[0].tolist(), outer_reach_bound_m=outer, current_eef_radius_m=float(np.linalg.norm(points[-1]-points[0])),
                inverse_condition=round(ratio,6), near_singular=ratio<.025, joint_positions=q.round(5).tolist(),
                joint_limit_margin=float(margin) if margin is not None else None)


def pad_ids(robot,model):
    gripper=robot.gripper['right']; groups=[]
    for side in ('left_fingerpad','right_fingerpad'):
        names=gripper.important_geoms.get(side,[]); names=[names] if isinstance(names,str) else names
        ids={int(model.geom(n).id) for n in names}
        if not ids: raise ValueError('Native gripper has no identified left/right pad geometry')
        groups.append(ids)
    return groups


def candidate_poses(env,gid,offset,pads):
    m,d=env.sim.model._model,env.sim.data._data; robot=env.robots[0]; site=robot.eef_site_id['right']
    eef=d.site_xpos[site].copy(); current=d.site_xmat[site].reshape(3,3)
    sides=[d.geom_xpos[sorted(ids)].mean(axis=0) for ids in pads]; mid=np.mean(sides,axis=0)
    jaw=unit(sides[1]-sides[0]); root=m.body(robot.gripper['right'].root_body).id
    forward=mid-d.xpos[root]; forward=unit(forward-jaw*(forward@jaw))
    frame=current.T@np.column_stack((forward,jaw,np.cross(forward,jaw))); tool_offset=current.T@(mid-eef)
    center=d.geom_xpos[gid]; axes=d.geom_xmat[gid].reshape(3,3); box=m.geom_aabb[gid]
    near=axes.T@(eef-center)-box[:3]; longest=int(np.argmax(box[3:]))
    edge=box[:3].copy(); edge[longest]+=np.clip(near[longest],-.82*box[3+longest],.82*box[3+longest])
    shoulder=d.xanchor[robot.composite_controller.part_controllers['right'].joint_index[0]]
    ahead=center-shoulder; ahead[2]=0
    if np.linalg.norm(ahead)<1e-6: ahead=forward.copy()
    ahead=unit(ahead); thin_axes=axes[:,np.argsort(box[3:])].T
    # For a broad plate its centre is often inaccessible to the jaws; try the
    # nearest reachable-looking rim as well, without extending the collision shape.
    rim=axes@(box[:3]+np.clip(near,-.9*box[3:],.9*box[3:])) if not np.any(offset) else offset
    side=np.array([-ahead[1],ahead[0],0.])
    for point_off, approach in [(offset,ahead), (offset,unit(ahead+[0,0,-.45])),
                                 (offset if np.any(offset) else axes@edge,ahead),
                                 (offset,np.array([0.,0.,-1.])),
                                 (rim,unit(ahead+.5*side)), (rim,unit(ahead-.5*side))]:
        # Align jaw closure with a thin transverse dimension, not the length of a handle.
        close=next(v for v in thin_axes if abs(v@approach)<.85)
        close=unit(close-approach*(close@approach)); close*=1 if close@jaw>=0 else -1
        rot=np.column_stack((approach,close,np.cross(approach,close)))@frame.T
        pos=center+point_off-rot@tool_offset
        yield dict(rotation=rot, contact=pos, pre=pos-.09*approach, offset=point_off,
                   approach_offset=point_off-.09*approach)


def auto_stances(control, target):
    if not control.get('mobile_base_available'):return []
    delta=(np.asarray(control['base_rotation_world']).T@(target-control['base_position_world']))[:2]
    if np.linalg.norm(delta)<1e-7:return []
    direction=unit(delta); side=np.array([-direction[1],direction[0]])
    return [dict(velocity=[*(.23*direction+s*.47*side),0.],steps=80,torso=0.) for s in (1,-1)]


@contextmanager
def guarded(env, cancelled):
    guard=NativePhysicsGuard(env); orig=env.sim.step2
    def step():
        if cancelled(): raise InterruptedError('Contact route screening cancelled')
        orig(); guard.check()
    env.sim.step2=step
    try: yield guard
    finally: env.sim.step2=orig


def contact_sides(m,d,gid,pads,hand):
    touched=set(); body=int(m.geom_bodyid[gid]); link=int(m.body_weldid[body]); on_link=False
    for c in d.contact[:d.ncon]:
        if c.dist>.0001:continue
        for pad,other in ((int(c.geom1),int(c.geom2)),(int(c.geom2),int(c.geom1))):
            if pad not in hand: continue
            other_body=int(m.geom_bodyid[other])
            if other_body==body or (link!=0 and m.body_weldid[other_body]==link):on_link=True
            for i,group in enumerate(pads):
                if pad in group and other==gid:touched.add(i)
    return touched,on_link


def try_route(env,gid,pads,p,mode,cancelled):
    m,d=env.sim.model._model,env.sim.data._data; robot=env.robots[0]; site=robot.eef_site_id['right']
    opening=float(np.clip(np.mean(np.abs(d.qpos[robot._ref_gripper_joint_pos_indexes['right']])),0,.04))
    body=m.body(m.geom_bodyid[gid]).name; rot=p['rotation'].tolist(); center=m.geom(gid).name
    hand={int(m.geom(n).id) for n in robot.gripper['right'].contact_geoms}; hand.update(*pads)
    state=dict(eef_position=d.site_xpos[site].tolist(),eef_rotation=d.site_xmat[site].reshape(3,3).tolist())
    rows=[dict(stage=s,steps=n,position_world=pt.tolist(),rotation_world=rot,gripper=g) for s,n,pt,g in
          [('approach',22,p['pre'],-1),('contact',18,p['contact'],-1),('grasp',18,p['contact'],1),
           ('release',18,p['contact'],-1),('retreat',32,p['pre'],-1)]]
    path,_=compile_trajectory({'waypoints':rows},state,opening)
    reach=screen_free_motion(env,path,cancelled=cancelled)
    if not reach['passed']:return {'reason':reach.get('error'),'stage':'approach_ik','geoms':reach.get('geoms',[])}
    for item in path:item['contact_body_names']=[] if item['stage']=='approach' else [body]
    mark_releases(path,None,[])
    bridge=RoboCasaRuntimeBridge(env); executor=RobotActionExecutor(env,source='agent'); feedback=ContactFeedback(env)
    contact_steps=clear=0; grip_point=None; worst=arm_evidence(env); min_stage='start'; stage=None
    try:
        with guarded(env,cancelled) as guard:
            for i,item in enumerate(path):
                if stage!=item['stage']:
                    stage=item['stage']; guard.allow(item['contact_body_names'])
                    if stage=='release':
                        if contact_steps<2:return {'reason':'no sustained exact pad contact','stage':'grasp'}
                        grip_point=d.site_xpos[site].copy()
                        local_anchor=d.geom_xmat[gid].reshape(3,3).T@(grip_point-d.geom_xpos[gid])
                resolved=feedback.before(item); target=AgentTarget(resolved['position_world'],resolved['rotation_world'],resolved['gripper'])
                executor.step(bridge.action(target)); env.sim.forward(); feedback.after(item)
                if np.linalg.norm(d.site_xpos[site]-target.position_world)>NATIVE_PREFLIGHT_TRACKING_M:
                    return {'reason':'native arm target not tracked','stage':stage}
                if i%5==0 or i==len(path)-1:
                    card=arm_evidence(env)
                    if card['inverse_condition']<worst['inverse_condition']:worst,min_stage=card,stage
                if stage in ('grasp','release','retreat'):
                    sides,on_link=contact_sides(m,d,gid,pads,hand)
                    if stage=='grasp':contact_steps=contact_steps+1 if len(sides)>=(2 if mode=='pinch' else 1) else 0
                    else:clear=0 if on_link else clear+1
            distance=float(np.linalg.norm(d.site_xpos[site]-grip_point))
            relative=float(np.linalg.norm(d.site_xpos[site]-(d.geom_xpos[gid]+d.geom_xmat[gid].reshape(3,3)@local_anchor)))
            endpoint_error=float(np.linalg.norm(d.site_xpos[site]-p['pre']))
            if clear<3 or min(distance,relative)<.025 or endpoint_error>NATIVE_PREFLIGHT_TRACKING_M:
                return {'reason':'exit did not physically clear target and reach the retreat pose','stage':'retreat'}
            return dict(passed=True,geom_name=center,body_name=body,mode=mode,contact_steps=contact_steps,clear_steps=clear,
                measured_withdrawal_m=distance,relative_withdrawal_m=relative,retreat_position_world=p['pre'].tolist(),contact_eef_world=p['contact'].tolist(),
                approach_offset_world=p['approach_offset'].tolist(),contact_offset_world=p['offset'].tolist(),
                orientation={'reference':'world','rotvec_rad':Rotation.from_matrix(rot).as_rotvec().tolist()},
                worst_inverse_condition=worst['inverse_condition'],worst_stage=min_stage,worst_arm_q=worst['joint_positions'],
                sampled_near_singular=worst['near_singular'],peak_robot_force_n=guard.max_force)
    except RuntimeError as error:
        return {'reason':str(error),'stage':stage,'geoms':error.contact['geoms'] if isinstance(error,RobotContactViolation) else []}


def screen_routes(runtime,args):
    selector=args.get('checkpoint_id',''); key=(runtime.continuation_id or '') if selector=='current' else '' if selector=='initial' else selector
    cp=runtime.checkpoints.get(key,runtime._checkpoint_context()) if key else None
    state=cp['state'] if cp else runtime.state; ctrl=state.get('control',{}); commands=args['base_commands']
    if ctrl.get('held_payloads') or ctrl.get('gripping_fixture') or (cp and cp['program'][-1].get('carried_body')):
        raise ValueError('Contact route screening needs an empty hand; select an empty-hand checkpoint')
    offset=np.asarray(args['contact_offset_world'],dtype=float); mode=args['mode']
    if mode not in ('pinch','touch') or offset.shape!=(3,) or not np.isfinite(offset).all() or len(commands)>2:
        raise ValueError('Expected pinch/touch, a finite world pad offset and at most two base commands')
    env,_=runtime._prepare_probe(cp)
    if env is runtime.env: raise RuntimeError('Contact screening requires an independently owned native instance')
    m,d=env.sim.model._model,env.sim.data._data; gid=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_GEOM,args['geom_name'])
    if gid<0 or not (m.geom_contype[gid] or m.geom_conaffinity[gid]) or m.body(m.geom_bodyid[gid]).name.startswith(('robot','mobilebase','gripper')):
        raise ValueError('Select an exact non-robot collision geom')
    pads=pad_ids(env.robots[0],m); cancelled=runtime.stop_event.is_set
    commands=commands or auto_stances(ctrl,d.geom_xpos[gid]); prev=cp['program'][-1] if cp else {}
    moves=[reposition_program({**cmd,'carried_body':''},state,prev)[0] for cmd in commands]
    eligible=[]; stances=[]; root=capture_checkpoint(env)
    try:
        for idx,(cmd,move) in enumerate(zip([None,*commands],[[],*moves])):
            if cancelled():raise InterruptedError('Contact route screening cancelled')
            restore_checkpoint(env,root); row={'index':idx,'move_base':cmd,'tried':0,'rejections':[]}; stances.append(row)
            if move:
                with guarded(env,cancelled) as guard:
                    guard.allow([]); executor=RobotActionExecutor(env,source='agent')
                    try:
                        for item in move: executor.step(mobile_action(env,item)); env.sim.forward()
                    except RuntimeError as error:
                        row['rejections'].append({'reason':str(error),'stage':'base_travel'}); continue
            row['arm']=arm_evidence(env); row['arm']['target_radius_m']=float(np.linalg.norm(d.geom_xpos[gid]-row['arm']['shoulder_world']))
            if ctrl.get('mobile_base_available'):
                base,_=env.robots[0].composite_controller.part_controllers['base'].get_base_pose()
                row['base_position_world']=base.tolist()
            row['arm']['joint_names']=[m.joint(j).name for j in env.robots[0].composite_controller.part_controllers['right'].joint_index]
            stash=capture_checkpoint(env); seen=set()
            for p in list(candidate_poses(env,gid,offset,pads)):
                sig=tuple(np.round(np.r_[p['contact'],p['rotation'].ravel()],5))
                if sig in seen:continue
                seen.add(sig); restore_checkpoint(env,stash); row['tried']+=1
                if cancelled():raise InterruptedError('Contact route screening cancelled')
                try:outcome=try_route(env,gid,pads,p,mode,cancelled)
                except ValueError as error: outcome={'reason':str(error),'stage':'route_compilation'}
                if outcome.get('passed'):eligible.append({'stance_index':idx,**outcome})
                else:row['rejections'].append(outcome)
    finally:restore_checkpoint(env,root)
    eligible.sort(key=lambda c:(-c['worst_inverse_condition'],c['peak_robot_force_n']))
    return dict(scope='private_native_access_only',from_checkpoint=key,stances=stances,choices=eligible[:4],
                tested=sum(s['tried'] for s in stances),passed_count=len(eligible),
                guidance='Only choices passed approach, requested pad contact and retreat before changing the target state. '
                'Rehearse your chosen move_base (null means stay) and contact recipe. Recheck exit under load after moving the part. '
                'Outer reach is an upper bound, not a workspace certificate. Inverse condition of [Jpos; 0.3m*Jrot] near zero '
                'indicates a local singularity risk; it ranks routes, never overrides physics. Empty choices are not proof of impossibility.')

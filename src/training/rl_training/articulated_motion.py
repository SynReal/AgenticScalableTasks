"""Compile Agent-selected native slide/hinge constraints, never task names."""
import math
import numpy as np
from scipy.spatial.transform import Rotation
from .continuous_execution import ExecutionLimits, compile_trajectory, pad_offset_for_rotation


def joint_contact_pose(spec, position):
    """Transform the selected contact point, then subtract the rotated pad offset.

    Fixed-orientation pushing must not rotate the palm-to-pad vector with a door.
    Legacy specs without contact_point preserve their previous zero-offset path.
    """
    delta = position-spec['initial_position']
    axis,anchor=np.asarray(spec['axis_world']),np.asarray(spec['anchor_world'])
    rotation=Rotation.from_rotvec(axis*delta) if spec['type']=='hinge' else Rotation.identity()
    initial_rotation=np.asarray(spec['contact_rotation'])
    tool_rotation=rotation.as_matrix()@initial_rotation if spec['contact_mode']=='grasp' else initial_rotation
    point=np.asarray(spec.get('contact_point',spec['contact_eef']))
    moved=anchor+rotation.apply(point-anchor) if spec['type']=='hinge' else point+axis*delta
    pad_local=np.asarray(spec.get('pad_offset_local',[0.,0.,0.]))
    return moved-tool_rotation@pad_local,tool_rotation


def mechanism_measurements(arguments, joint, geom):
    """Advisory geometry for the selected mechanism, not a selected task motion."""
    axis=np.asarray(joint['axis_world'],dtype=float);axis=axis/np.linalg.norm(axis)
    anchor=np.asarray(joint['anchor_world'],dtype=float)
    point=np.asarray(geom['position'],dtype=float)+np.asarray(arguments['contact_offset_world'],dtype=float)
    delta=float(arguments['target_position'])-float(joint['position'])
    radial=point-anchor-axis*np.dot(point-anchor,axis)
    tangent=np.cross(axis,radial) if joint['type']=='hinge' else axis
    length=float(np.linalg.norm(tangent))
    direction=tangent/max(length,1e-12)*np.sign(delta)
    end=(anchor+Rotation.from_rotvec(axis*delta).apply(point-anchor)
         if joint['type']=='hinge' else point+axis*delta)
    return {'joint_name':joint.get('name',arguments.get('joint_name')),'type':joint['type'],
            'body_name':arguments['body_name'],'geom_name':arguments.get('geom_name'),
            'position':float(joint['position']),'target_position':float(arguments['target_position']),
            'axis_world':axis.tolist(),'anchor_world':anchor.tolist(),'contact_point_world':point.tolist(),
            'target_contact_point_world':end.tolist(),'motion_tangent_world':direction.tolist(),
            'lever_arm_m':float(np.linalg.norm(radial)) if joint['type']=='hinge' else None,
            'scope':'selected measured mechanism; not a collision or contact certificate',
            'guidance':'Choose contact leverage and approach side from measured motion; push cannot pull. '
                       'EEF arrival does not prove contact or joint progress. A small lever arm needs another contact point, not a higher force limit.'}


def compile_joint_motion(arguments, state, joint, geom, frequency=20, *, short_probe=False):
    limits = ExecutionLimits()
    target, current = float(arguments['target_position']), float(joint['position'])
    kind = joint['type']
    if kind not in ('slide', 'hinge') or not math.isfinite(target):
        raise ValueError('Select a finite native slide/hinge target')
    low, high = joint['range']
    if joint.get('limited', True) and not low <= target <= high:
        raise ValueError('Requested fixture target exceeds native joint limits')
    delta = target-current
    if abs(delta) > (math.pi if kind == 'hinge' else .6):
        raise ValueError('Split large joint operations into checkpointed stages')
    axis, anchor, center, approach, offset = [np.asarray(v, dtype=float) for v in (
        joint['axis_world'], joint['anchor_world'], geom['position'],
        arguments['approach_offset_world'], arguments['contact_offset_world'])]
    matrix = np.asarray(arguments['rotation_world'], dtype=float)
    if (any(v.shape != (3,) or not np.isfinite(v).all() for v in (axis, anchor, center, approach, offset))
            or np.linalg.norm(axis) < 1e-8 or matrix.shape != (3,3)
            or not np.isfinite(matrix).all() or not np.allclose(matrix.T@matrix, np.eye(3), atol=1e-6)
            or np.linalg.det(matrix) < 0 or arguments['gripper'] not in (-1,1)):
        raise ValueError('Invalid measured joint geometry or model contact pose')
    axis = axis / np.linalg.norm(axis)
    pad_offset = pad_offset_for_rotation(state, matrix)
    contact = center+offset-pad_offset
    rows = [dict(position_world=(center+approach-pad_offset).tolist(), rotation_world=matrix.tolist(),
                 gripper=-1, steps=18, stage='approach'),
            dict(position_world=contact.tolist(), rotation_world=matrix.tolist(),
                 gripper=-1, steps=14, stage='contact'),
            dict(position_world=contact.tolist(), rotation_world=matrix.tolist(),
                 gripper=arguments['gripper'], steps=14, stage='grasp')]
    program, timing = compile_trajectory({'waypoints': rows,
        'contact_body_names': [arguments['body_name']]}, state, state['gripper_opening_m'], frequency=frequency)
    mode = arguments.get('contact_mode','grasp')
    if mode not in ('push','grasp'): raise ValueError('Unknown contact mode')
    pivot_point=contact if mode=='grasp' else center+offset
    radius = float(np.linalg.norm(np.cross(pivot_point-anchor, axis))) if kind == 'hinge' else 1.
    distance = radius*abs(delta)
    angle = abs(delta) if kind == 'hinge' else 0.
    duration = max(.8, 1.875*distance/limits.contact_speed_m_s,
        math.sqrt(5.774*distance/limits.contact_acceleration_m_s2),
        math.sqrt(3.516*radius*angle**2/limits.contact_acceleration_m_s2),
        1.875*angle/limits.angular_speed_rad_s,
        math.sqrt(5.774*angle/limits.angular_acceleration_rad_s2))
    steps = math.ceil(duration*frequency)
    if len(program)+steps > limits.max_steps:
        raise ValueError('Joint operation exceeds rate-limited program budget; split it')
    index = len(timing['segments'])
    timing['segments'].append(dict(start=len(program), steps=steps, requested_steps=steps, stage='manipulate'))
    force_limit = float(arguments.get('force_limit_n',30.))
    if not math.isfinite(force_limit) or not 5 <= force_limit <= 60:
        raise ValueError('Soft contact force limit must be 5..60 N, below native hard limit')
    feedback = dict(joint_name=joint.get('name',arguments.get('joint_name','')), type=kind,
        initial_position=current,target_position=target,axis_world=axis.tolist(),anchor_world=anchor.tolist(),
        contact_eef=contact.tolist(),contact_point=(center+offset).tolist(),pad_offset_local=(matrix.T@pad_offset).tolist(),
        probe_contact_point_world=pivot_point.tolist(),
        contact_rotation=matrix.tolist(),contact_mode=mode,force_limit_n=force_limit)
    for item in program:
        if item['stage'] in ('contact','grasp'):
            item['soft_contact_limit_n']=force_limit
    pilot_steps = min(steps-1, max(2, round(frequency))) if short_probe and abs(delta) > (
        .003 if kind == 'slide' else .015) else 0
    if pilot_steps:
        feedback['probe_geom'] = arguments['geom_name']
    for i in range(1, steps+1):
        t = i/steps
        progress = delta*(10*t**3-15*t**4+6*t**5)
        position,orientation=joint_contact_pose(feedback,current+progress)
        program.append(dict(position_world=position.tolist(), rotation_world=orientation.tolist(),
            gripper=arguments['gripper'], stage='manipulate', segment_index=index,
            joint_feedback=feedback, verify_joint_progress=i==steps))
        if i <= pilot_steps:
            program[-1]['probe_tick'] = i
            program[-1]['probe_ticks'] = pilot_steps
    timing['steps'] = len(program)
    return program, timing

"""Model-authored trajectory compilation and local, physics-step monitoring.

No task plan lives here. Preflight uses a separate MjData; committed execution
keeps the existing session, model, cameras and initial state. A fault freezes
simulation at its measured state, not a physical robot emergency brake.
"""
from dataclasses import asdict, dataclass
import copy
import heapq
import math
from contextlib import nullcontext
from itertools import product
import time

import numpy as np
from scipy.spatial.transform import Rotation

try:
    from .model_agent import validate_program
except ImportError:  # Direct import from the existing RLinf launcher.
    from model_agent import validate_program


@dataclass(frozen=True)
class ExecutionLimits:
    # These are reference limits for the native OSC controller, not raw
    # teleportation speeds.  The previous .20 m/s/.5 m/s² defaults made every
    # long transit spend most of its time in very conservative easing.  The
    # higher, still bounded values preserve quintic zero-velocity endpoints
    # and are checked by the same native preflight and live physics guard.
    speed_m_s: float = .30
    acceleration_m_s2: float = .8
    contact_speed_m_s: float = .08
    contact_acceleration_m_s2: float = .3
    angular_speed_rad_s: float = 1.0
    angular_acceleration_rad_s2: float = 2.5
    opening_speed_m_s: float = .06
    opening_acceleration_m_s2: float = .15
    joint_speed_rad_s: float = 2.
    joint_excursion_rad: float = .01
    tracking_position_m: float = .05
    tracking_rotation_rad: float = .35
    unexpected_penetration_m: float = .0005
    max_penetration_m: float = .003
    grasp_force_n: float = 40.
    control_gap_s: float = .25
    max_steps: int = 1200

    def __post_init__(self):
        if any(not math.isfinite(v) or v <= 0 for v in asdict(self).values()):
            raise ValueError('Execution limits must be finite and positive')


def compile_trajectory(arguments, state, opening, frequency=20, limits=None):
    """Quintic translation + shortest-arc SO(3); zero v/a at boundaries.

    Requested steps are minima. Time is increased to honor reference bounds;
    this does not certify measured robot velocity or absence of collision.
    """
    limits = limits or ExecutionLimits()
    # Generic compiled primitives may expand an authored action into a small
    # number of internal stages (for example, up to four transport poses).
    # Keep the compiler bound aligned with the public complete-plan schema.
    validate_program(arguments, max_waypoints=16)
    if frequency <= 0 or not math.isfinite(frequency):
        raise ValueError('Invalid control frequency')
    position = np.asarray(state['eef_position'], dtype=float)
    rotation = Rotation.from_matrix(state['eef_rotation'])
    if not math.isfinite(opening) or not 0 <= opening <= .04:
        raise ValueError('Initial gripper opening must be in 0..0.04 m')
    result, segments = [], []
    current_position = position.copy()
    route_exclusions = set(arguments.get("route_exclude_body_names", []) or [])
    route_exclusions.update(arguments.get("contact_body_names", []) or [])
    for row in _route_waypoint_rows(
            arguments["waypoints"], current_position, state,
            route_exclusions=route_exclusions,
            initial_gripper=(-1 if float(opening) > .02 else 1)):
        target = np.asarray(row['position_world'], dtype=float)
        target_rotation = Rotation.from_matrix(row['rotation_world'])
        rotvec = (target_rotation * rotation.inv()).as_rotvec()
        distance, angle = np.linalg.norm(target-position), np.linalg.norm(rotvec)
        target_opening = .04 if row['gripper'] == -1 else 0.
        opening_delta = abs(target_opening-opening)
        contact_stage = row.get('stage') in {'contact', 'grasp', 'manipulate', 'place', 'release'}
        speed = min(limits.speed_m_s, limits.contact_speed_m_s) if contact_stage else limits.speed_m_s
        acceleration = min(limits.acceleration_m_s2, limits.contact_acceleration_m_s2) if contact_stage else limits.acceleration_m_s2
        duration = max(row['steps']/frequency,
            1.875*distance/speed, math.sqrt(5.774*distance/acceleration),
            1.875*angle/limits.angular_speed_rad_s, math.sqrt(5.774*angle/limits.angular_acceleration_rad_s2),
            1.875*opening_delta/limits.opening_speed_m_s,
            math.sqrt(5.774*opening_delta/limits.opening_acceleration_m_s2))
        n = max(1, math.ceil(duration*frequency))
        if len(result)+n > limits.max_steps:
            raise ValueError('Rate-limited program exceeds execution budget; revise the plan')
        segment = {'start': len(result), 'steps': n, 'requested_steps': row['steps']}
        if row.get("stage") is not None:
            segment["stage"] = str(row["stage"])
        segments.append(segment)
        for index in range(1,n+1):
            t=index/n
            blend=10*t**3-15*t**4+6*t**5
            result.append({'position_world':(position+(target-position)*blend).tolist(),
                'rotation_world':(Rotation.from_rotvec(rotvec*blend)*rotation).as_matrix().tolist(),
                'gripper':row['gripper'], 'opening_m':float(opening+(target_opening-opening)*blend),
                'stage': row.get('stage', 'unspecified'), 'segment_index': len(segments) - 1})
        position, rotation, opening = target, target_rotation, target_opening
        current_position = target.copy()
    return result, {'frequency_hz':frequency, 'steps':len(result), 'segments':segments, 'limits':asdict(limits)}


def _segment_hits_aabb(start, end, lower, upper):
    """Conservative segment/AABB test using a slab intersection."""
    start = np.asarray(start, dtype=float)
    end = np.asarray(end, dtype=float)
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    direction = end - start
    t_min, t_max = 0.0, 1.0
    for axis in range(3):
        if abs(float(direction[axis])) < 1e-10:
            if start[axis] < lower[axis] or start[axis] > upper[axis]:
                return False
            continue
        inv = 1.0 / direction[axis]
        near = (lower[axis] - start[axis]) * inv
        far = (upper[axis] - start[axis]) * inv
        if near > far:
            near, far = far, near
        t_min = max(t_min, near)
        t_max = min(t_max, far)
        if t_min > t_max:
            return False
    return True


def _route_waypoint_rows(rows, start_position, state, *, route_exclusions=None,
                         initial_gripper=-1):
    """Add measured, collision-free transit bends between authored poses.

    This is deliberately a geometric compiler feature, not a task policy. The
    Agent still authors every semantic waypoint. When the measured scene
    contains inflated AABBs, a blocked straight segment is replaced by the
    short visible path around nearby obstacle edges. If no such path
    exists, the original path is returned and native preflight remains the
    authoritative rejection mechanism.
    """
    envelopes = state.get("collision_envelopes", [])
    if not isinstance(envelopes, list) or not envelopes:
        return list(rows)
    exclusions = {str(name) for name in (route_exclusions or ()) if name}
    obstacles = []
    for envelope in envelopes:
        if not isinstance(envelope, dict):
            continue
        name = str(envelope.get("name", ""))
        if any(name == item or name.startswith(item + "_") for item in exclusions):
            continue
        lower = envelope.get("inflated_bounds_min", envelope.get("bounds_min"))
        upper = envelope.get("inflated_bounds_max", envelope.get("bounds_max"))
        try:
            lower = np.asarray(lower, dtype=float)
            upper = np.asarray(upper, dtype=float)
        except (TypeError, ValueError):
            continue
        if lower.shape != (3,) or upper.shape != (3,) or not (
                np.isfinite(lower).all() and np.isfinite(upper).all()):
            continue
        if np.any(upper <= lower):
            continue
        # The envelopes already include the measured tool clearance. A small
        # extra margin prevents a corner route from numerically grazing it.
        # The scene cache already includes finger clearance. Add a conservative
        # palm/hand margin for free transit, while the declared contact bodies
        # remain exempt so manipulation contact is not routed away.
        constraints = state.get('routing_constraints', {})
        margin = max(.015, float(constraints.get('hand_radius_m', .075))
                     - float(envelope.get('clearance_m', .06)))
        obstacles.append((lower - margin, upper + margin, name))
    if not obstacles:
        return list(rows)

    def blocked(a, b):
        return any(_segment_hits_aabb(a, b, lower, upper)
                   for lower, upper, _ in obstacles)

    def visible_nodes(start, goal):
        if not blocked(start, goal):
            return [start, goal]
        # Only obstacles intersecting the direct route's local bounding box
        # can force its first detour. This prevents a large kitchen scene
        # from creating a cubic visibility graph over unrelated fixtures.
        route_lower = np.minimum(start, goal) - 0.05
        route_upper = np.maximum(start, goal) + 0.05
        relevant_obstacles = [
            obstacle for obstacle in obstacles
            if np.all(obstacle[1] >= route_lower)
            and np.all(obstacle[0] <= route_upper)
        ]
        if not relevant_obstacles:
            return [start, goal]

        nodes = [np.asarray(start, dtype=float), np.asarray(goal, dtype=float)]
        # A coarse shelf/wall AABB can span metres. Its far corner might be
        # visible to a point, but is not a useful auto-generated arm waypoint.
        # Limit only automatic excursions, never model-authored waypoints.
        length_budget = 2 * np.linalg.norm(goal - start) + .12
        midpoint = (start + goal) / 2
        corner_clearance = 0.01
        for lower, upper, _ in relevant_obstacles:
            lo, hi = lower - corner_clearance, upper + corner_clearance
            # Include a point on each long edge near the requested segment,
            # not exclusively the eight corners of e.g. a kitchen counter.
            near = np.clip(midpoint, lo, hi)
            axes = list(zip(lo, hi))
            candidates = set(product(*axes))
            if any(np.linalg.norm(p-start) + np.linalg.norm(p-goal) > length_budget for p in candidates):
                for axis in range(3):
                    candidates.update(product(*[(near[i],) if i == axis else axes[i] for i in range(3)]))
            for coords in sorted(candidates):
                point = np.asarray(coords)
                if np.linalg.norm(point-start) + np.linalg.norm(point-goal) <= length_budget:
                    nodes.append(point)
        # Visibility graph over obstacle corners. This remains small for the
        # bounded routing index sent to the Agent (normally <= 48 envelopes).
        count = len(nodes)
        distances = [math.inf] * count
        previous = [None] * count
        distances[0] = 0.0
        queue = [(0.0, 0)]
        while queue:
            distance, index = heapq.heappop(queue)
            if distance != distances[index]:
                continue
            if index == 1:
                break
            for other in range(count):
                # Keep the graph small, but check each candidate edge against
                # every measured obstacle, including fixtures outside the
                # direct route's local bounding box.
                if other == index or blocked(nodes[index], nodes[other]):
                    continue
                candidate = distance + float(np.linalg.norm(nodes[other] - nodes[index]))
                if candidate < distances[other] and candidate + np.linalg.norm(nodes[other] - goal) <= length_budget:
                    distances[other] = candidate
                    previous[other] = index
                    heapq.heappush(queue, (candidate, other))
        if not math.isfinite(distances[1]):
            return [start, goal]
        path = []
        index = 1
        while index is not None:
            path.append(nodes[index])
            index = previous[index]
        return list(reversed(path))

    routed = []
    current = np.asarray(start_position, dtype=float)
    current_gripper = int(initial_gripper)
    for row in rows:
        target = np.asarray(row["position_world"], dtype=float)
        # Never bend contact/transport paths behind the Agent's back. A
        # carried object or articulated fixture needs native dynamic checking,
        # not a point-path detour against its frozen initial geometry.
        free_stage = row.get('stage') in (None, 'transit', 'approach', 'retreat', 'place_approach')
        path = visible_nodes(current, target) if free_stage else [current, target]
        # Preserve the authored waypoint and gripper event. Transit points use
        # the same event state, so a close/release only occurs at the selected
        # endpoint, never at an automatically inserted bend.
        for point in path[1:-1]:
            routed.append({
                "position_world": point.tolist(),
                "rotation_world": row["rotation_world"],
                # A transit bend must not begin an endpoint's grasp/release
                # event early. Keep the previous opening until the authored
                # semantic waypoint is reached.
                "gripper": current_gripper,
                "steps": max(12, min(60, int(row["steps"]) // 2)),
                **({"stage": "transit"} if row.get("stage") is not None else {}),
            })
        routed.append(row)
        current = target
        current_gripper = row["gripper"]
    return routed


def pad_offset_for_rotation(state, target_rotation):
    """Return EEF-to-pad at target orientation (legacy palm offset fallback).

    OSC controls the grip site, not the palm collision geom center. Their
    origins can be centimetres apart even on the same native gripper.
    """
    target = Rotation.from_matrix(np.asarray(target_rotation, dtype=float))
    current = Rotation.from_matrix(np.asarray(state["eef_rotation"], dtype=float))
    geometry = state.get("gripper_geometry")
    if not isinstance(geometry, list):
        return np.zeros(3, dtype=float)
    for item in reversed(geometry):
        if not isinstance(item, dict):
            continue
        value=item.get('eef_to_pad_world')
        if value is None:value=item.get('palm_to_pad_world')
        if value is None:continue
        measured = np.asarray(value, dtype=float)
        if measured.shape == (3,) and np.isfinite(measured).all():
            return target.apply(current.inv().apply(measured))
    return np.zeros(3, dtype=float)


def compile_pick_place(arguments, state, object_entity, target_entity,
                       opening, frequency=20, limits=None):
    """Compile a generic object-to-region manipulation primitive.

    The caller (the Agent) chooses the measured object body, target body/geom,
    grasp and placement offsets, orientation, and lift height.  This helper
    only resolves those measured entities and expands them into a continuous
    open -> approach -> close -> lift -> transport -> place -> release ->
    retreat sequence.  It deliberately does not inspect task names or
    predicate ids.
    """
    limits = limits or ExecutionLimits()
    if not isinstance(object_entity, dict) or object_entity.get("error"):
        raise ValueError("Unknown object body")
    if not isinstance(target_entity, dict) or target_entity.get("error"):
        raise ValueError("Unknown target body")
    object_geoms = [
        geom for geom in object_entity.get("geoms", [])
        if isinstance(geom, dict) and geom.get("collision")
    ]
    if not object_geoms:
        object_geoms = [
            geom for geom in object_entity.get("geoms", [])
            if isinstance(geom, dict) and geom.get("position") is not None
        ]
    if not object_geoms:
        raise ValueError("Object body has no measured geometry")
    target_geom_name = str(arguments.get("target_geom_name", "") or "").strip()
    target_region = str(arguments.get("target_region", "") or "").strip()
    target_geoms = [
        geom for geom in target_entity.get("geoms", [])
        if isinstance(geom, dict)
    ]
    selected_target = None
    # A named semantic region is preferred when supplied. Models often include
    # an inspected collision geom as extra evidence; using that wall/rim geom
    # as the placement center would be physically wrong for an open region.
    if target_region:
        region_name = target_region
        selected_target = next(
            (geom for geom in target_geoms
             if geom.get("name") == region_name
             or geom.get("name") == f"{target_entity.get('name')}_reg_{region_name}"
             or str(geom.get("name", "")).endswith(f"_reg_{region_name}")),
            None,
        )
        if selected_target is None:
            raise ValueError(f"Unknown target region: {target_region}")
    elif target_geom_name:
        selected_target = next(
            (geom for geom in target_geoms if geom.get("name") == target_geom_name),
            None,
        )
        if selected_target is None:
            raise ValueError(f"Unknown target geometry: {target_geom_name}")
    else:
        raise ValueError("Provide target_geom_name or target_region")

    def measured_point(geom, label):
        point = np.asarray(geom.get("position"), dtype=float)
        if point.shape != (3,) or not np.isfinite(point).all():
            raise ValueError(f"Measured {label} geometry has invalid position")
        return point

    # Use the center of the measured collision envelope for the grasp point.
    # This avoids depending on arbitrary body origins while remaining valid
    # for both primitive objects and articulated descendants.
    object_points = np.asarray(
        [measured_point(geom, "object") for geom in object_geoms], dtype=float)
    object_sizes = np.asarray([
        np.asarray(geom.get("size", [0., 0., 0.]), dtype=float)
        for geom in object_geoms
    ])
    if object_sizes.ndim != 2 or object_sizes.shape[1] != 3:
        raise ValueError("Object geometry sizes are invalid")
    object_center = np.mean(object_points, axis=0)
    lower = np.min(object_points - np.abs(object_sizes), axis=0)
    upper = np.max(object_points + np.abs(object_sizes), axis=0)
    object_center = (lower + upper) / 2.
    target_center = measured_point(selected_target, "target")

    approach_offset = np.asarray(arguments["approach_offset_world"], dtype=float)
    place_offset = np.asarray(arguments["place_offset_world"], dtype=float)
    rotation = np.asarray(arguments["rotation_world"], dtype=float)
    lift_height = float(arguments["lift_height_m"])
    if (approach_offset.shape != (3,) or place_offset.shape != (3,)
            or rotation.shape != (3, 3)
            or not np.isfinite(approach_offset).all()
            or not np.isfinite(place_offset).all()
            or not np.isfinite(rotation).all()
            or not np.isfinite(lift_height)
            or lift_height < .02 or lift_height > .8):
        raise ValueError("Invalid pick-and-place geometry or lift height")
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=.002) or np.linalg.det(rotation) <= 0:
        raise ValueError("Rotation must be close to a proper orthonormal matrix")
    if arguments.get("gripper") != 1:
        raise ValueError("Pick-and-place requires gripper=1 for the grasp phase")

    pad_offset = pad_offset_for_rotation(state, rotation)

    object_grasp = object_center - pad_offset
    object_approach = object_center + approach_offset - pad_offset
    object_lift = object_grasp + np.array([0., 0., lift_height])
    target_place = target_center + place_offset - pad_offset
    target_approach = target_place + np.array([0., 0., lift_height])
    transit_waypoints = arguments.get("transit_waypoints_world", []) or []
    if not isinstance(transit_waypoints, list) or len(transit_waypoints) > 4:
        raise ValueError("transit_waypoints_world must contain at most four poses")
    transit_points = []
    for point in transit_waypoints:
        value = np.asarray(point, dtype=float)
        if value.shape != (3,) or not np.isfinite(value).all():
            raise ValueError("Transit waypoint positions must be finite 3-vectors")
        transit_points.append(value)
    rows = {
        "rationale": arguments["rationale"],
        "contact_body_names": [str(arguments["object_body_name"])],
        "waypoints": [
            {"position_world": object_approach.tolist(),
             "rotation_world": rotation.tolist(), "gripper": -1, "steps": 18,
             "stage": "approach"},
            {"position_world": object_grasp.tolist(),
             "rotation_world": rotation.tolist(), "gripper": -1, "steps": 20,
             "stage": "contact"},
            {"position_world": object_grasp.tolist(),
             "rotation_world": rotation.tolist(), "gripper": 1, "steps": 14,
             "stage": "grasp"},
            {"position_world": object_lift.tolist(),
             "rotation_world": rotation.tolist(), "gripper": 1, "steps": 24,
             "stage": "lift"},
            *[
                {"position_world": point.tolist(),
                 "rotation_world": rotation.tolist(), "gripper": 1, "steps": 48,
                 "stage": "transfer"}
                for point in transit_points
            ],
            {"position_world": target_approach.tolist(),
             "rotation_world": rotation.tolist(), "gripper": 1, "steps": 38,
             "stage": "place_approach"},
            {"position_world": target_place.tolist(),
             "rotation_world": rotation.tolist(), "gripper": 1, "steps": 24,
             "stage": "place"},
            {"position_world": target_place.tolist(),
             "rotation_world": rotation.tolist(), "gripper": -1, "steps": 14,
             "stage": "release"},
            {"position_world": target_approach.tolist(),
             "rotation_world": rotation.tolist(), "gripper": -1, "steps": 18,
             "stage": "retreat"},
        ],
    }
    program, timing = compile_trajectory(rows, state, opening,
                                         frequency=frequency, limits=limits)
    for item in program:
        if item['stage'] in {'lift', 'transfer', 'place_approach', 'place'}:
            item['carried_body'] = str(arguments['object_body_name'])
    return program, [str(arguments["object_body_name"])], timing


class ExecutionViolation(RuntimeError):
    def __init__(self, evidence):
        self.evidence=evidence
        super().__init__(evidence['code'])


class PhysicsMonitor:
    def __init__(self, session, *, contact_body_names=('obj_main',), limits=None):
        self.session=session
        self.limits=limits or ExecutionLimits()
        self.samples=0
        self.max_penetration=0.
        self.max_tracking=0.
        self.max_force=0.
        self.max_joint_speed=0.
        m=session.model
        root=m.body('robot0_base').id
        def descendant(body,ancestor):
            while body and body != ancestor:body=int(m.body_parentid[body])
            return body==ancestor
        self.robot_bodies={b for b in range(m.nbody) if descendant(b,root)}
        if not isinstance(contact_body_names, (list, tuple)) or len(contact_body_names) > 4:
            raise ValueError('At most four exact intended-contact bodies may be declared')
        self.contact_body_names=tuple(contact_body_names)
        targets=set()
        for name in self.contact_body_names:
            try:
                body=m.body(name).id
            except (KeyError, ValueError):
                raise ValueError(f'Intended-contact body does not exist: {name}') from None
            if descendant(body,root):
                raise ValueError('Robot bodies cannot be declared as intended contact targets')
            targets.add(body)
        self.target_geoms={i for i in range(m.ngeom)
                           if any(descendant(int(m.geom_bodyid[i]),target) for target in targets)}
        self.finger_geoms={i for i in range(m.ngeom) if 'finger' in m.geom(i).name and int(m.geom_bodyid[i]) in self.robot_bodies}

    def check(self, session, action, substep):
        m,d,mj=session.model,session.data,session.mj
        self.samples+=1
        def reject(code, **details):
            raise ExecutionViolation({'code':code,'sim_time':float(d.time),'control_step':session.sequence,
                                      'substep':substep,**details})
        if not all(np.isfinite(v).all() for v in (d.qpos,d.qvel,d.qacc,d.ctrl)):
            reject('nonfinite_physics')
        q=d.qpos[session.qadr];low,high=m.jnt_range[session.arm_joints].T
        excursion=float(np.max(np.maximum(low-q,q-high)))
        if excursion>self.limits.joint_excursion_rad:reject('joint_limit',excursion_rad=excursion)
        speed=float(np.max(np.abs(d.qvel[session.dadr])))
        self.max_joint_speed=max(self.max_joint_speed,speed)
        if speed>self.limits.joint_speed_rad_s:reject('joint_speed',speed_rad_s=speed)
        for index,c in enumerate(d.contact[:d.ncon]):
            first,second=int(c.geom1),int(c.geom2)
            robot=bool({int(m.geom_bodyid[first]),int(m.geom_bodyid[second])}&self.robot_bodies)
            depth=max(0.,-float(c.dist)); self.max_penetration=max(self.max_penetration,depth)
            names=[m.geom(first).name,m.geom(second).name]
            if depth>self.limits.max_penetration_m:reject('penetration',depth_m=depth,geoms=names)
            intended=((first in self.finger_geoms and second in self.target_geoms)
                      or (second in self.finger_geoms and first in self.target_geoms))
            if robot and not intended and depth>self.limits.unexpected_penetration_m:
                reject('unexpected_contact',depth_m=depth,geoms=names)
            if robot:
                force=np.zeros(6);mj.mj_contactForce(m,d,index,force)
                magnitude=float(np.linalg.norm(force[:3]));self.max_force=max(self.max_force,magnitude)
                if magnitude>self.limits.grasp_force_n:reject('contact_force',force_n=magnitude,geoms=names)
        error=float(np.linalg.norm(d.site_xpos[session.site]-action['position_world']))
        self.max_tracking=max(self.max_tracking,error)
        if error>self.limits.tracking_position_m:reject('tracking_position',error_m=error)
        angle=float(np.linalg.norm((Rotation.from_matrix(action['rotation_world'])*
            Rotation.from_matrix(d.site_xmat[session.site].reshape(3,3)).inv()).as_rotvec()))
        if angle>self.limits.tracking_rotation_rad:reject('tracking_rotation',error_rad=angle)

    def summary(self):
        return {'samples':self.samples,'max_penetration_m':self.max_penetration,
                'max_tracking_m':self.max_tracking,'max_contact_force_n':self.max_force,
                'max_joint_speed_rad_s':self.max_joint_speed}


def preflight(session, program, *, contact_body_names=('obj_main',), limits=None, runtime_lock=None):
    """Copy the current dynamic state, NOT the environment or its assets."""
    probe=copy.copy(session)
    with runtime_lock or nullcontext():
        probe.data=session.mj.MjData(session.model)
        session.mj.mj_copyData(probe.data,session.model,session.data)
        probe.joint_target=session.joint_target.copy()
        probe.warnings=session.data.warning.number.copy()
    probe.renderer=None
    probe.substep_recorder=None
    monitor=PhysicsMonitor(probe,contact_body_names=contact_body_names,limits=limits)
    probe.substep_guard=monitor.check
    start=time.perf_counter()
    try:
        monitor.check(probe,program[0],-1)
        for action in program:probe.step(action,probe.sequence)
        return {'passed':True, 'steps':len(program),'wall_seconds':time.perf_counter()-start,**monitor.summary()}
    except ExecutionViolation as error:
        return {'passed':False,'violation':error.evidence,'wall_seconds':time.perf_counter()-start,**monitor.summary()}
    except (RuntimeError,ValueError) as error:
        return {'passed':False,'error':str(error),'wall_seconds':time.perf_counter()-start,**monitor.summary()}


def execute_trajectory(session, program, *, limits=None, realtime=True, stop=None, on_step=None,
                       runtime_lock=None, contact_body_names=('obj_main',)):
    """Local complete-program loop; no browser, model or network callbacks.

    on_step is for local recording. Slow recording causes a deadline violation,
    not a silent long pause. Model re-planning occurs before a new program only.
    """
    limits=limits or ExecutionLimits()
    monitor=PhysicsMonitor(session,contact_body_names=contact_body_names,limits=limits)
    previous_guard=getattr(session,'substep_guard',None)
    session.substep_guard=monitor.check
    started=time.perf_counter();last=None;max_gap=0.;completed=0
    initial_time=float(session.data.time)
    try:
        for index,action in enumerate(program):
            if stop is not None and stop.is_set():
                return {'completed':False,'reason':'cancelled','steps':completed,**monitor.summary()}
            if realtime:
                delay=started+index/session.frequency-time.perf_counter()
                if delay>0:
                    if stop is not None:
                        if stop.wait(delay):return {'completed':False,'reason':'cancelled','steps':completed,**monitor.summary()}
                    else:time.sleep(delay)
            now=time.perf_counter()
            if last is not None:
                gap=now-last;max_gap=max(max_gap,gap)
                if realtime and gap>limits.control_gap_s:
                    raise ExecutionViolation({'code':'control_deadline','gap_s':gap,'control_step':session.sequence})
            last=now
            if runtime_lock is None:
                session.step(action,session.sequence)
                if on_step is not None:on_step(action,session)
            else:
                with runtime_lock:
                    session.step(action,session.sequence)
                    if on_step is not None:on_step(action,session)
            completed+=1
        return {'completed':True,'steps':completed,'sim_seconds':float(session.data.time)-initial_time,
                'wall_seconds':time.perf_counter()-started,'max_control_gap_s':max_gap,**monitor.summary()}
    except ExecutionViolation as error:
        session.faulted=True
        return {'completed':False,'steps':completed,'violation':error.evidence,
                'max_control_gap_s':max_gap,**monitor.summary()}
    finally:
        session.substep_guard=previous_guard

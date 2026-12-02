"""Advisory manipulation skills, not trajectories or task-name dispatch policies.

Grounded in the admitted RoboCasa atomic task source. Task provenance below is
for coverage/audit only; runtime selection belongs to the model.
"""
from copy import deepcopy


def card(name, when, tools, required, procedure, verify, recovery):
    return dict(id=name, when=when, tools=tools, required_measurements=required,
                procedure=procedure, verify=verify, recovery=recovery)


SKILLS = {s['id']: s for s in [
    card('transfer_object', 'Grasp a free object and transfer it onto a support or into a receptacle.',
         ['run_pick_place', 'plan_segment'],
         'Exact object and destination bodies, collision geometry, opening/rim or support, pad offset, reachable grasp orientation.',
         'Open, approach, establish bilateral grasp, verify a short lift, carry through a clear corridor, lower to the measured region, release, retreat. Preserve unrelated contents/supports.',
         'Check the actual native predicate: containment differs from contact; required rack/tray contact and gripper distance also matter. A closed gripper is not a grasp.',
         'If grasp slips, reobserve the actual object pose and reacquire. If a suffix collides, reuse a verified checkpoint and change the corridor, not the goal.'),
    card('slide_fixture', 'Push or pull a prismatic drawer/rack along its measured axis.',
         ['operate_joint', 'release_and_settle', 'plan_segment'],
         'Native slide joint axis/range/current position and a specific contact body/geom; determine whether the predicate covers multiple joints.',
         'Choose push or grasp from contact geometry, approach on a clear side, move incrementally along the measured axis with force feedback, then release to a clear pose.',
         'Use native normalized fixture state or predicate; do not confuse metres with normalized open/closed fractions.',
         'If no progress, change contact placement or approach; if partly closed, extend from measured joint state. Do not push harder into an unrelated blocker.'),
    card('hinged_fixture', 'Open/close a hinged door or a gravity/inertia-assisted articulated part.',
         ['operate_joint', 'release_and_settle', 'plan_segment'],
         'Hinge pivot/axis/range, current angle, moving descendant geometry, reachable contact point and clear swept space.',
         'Choose contact mode and an angular target from measurements. Follow the hinge with feedback; after an assisted push release and let native physics settle. Gravity is not assumed to finish.',
         'Native open/closed state must hold after detached settling; arm endpoint alone does not prove fixture progress.',
         'Stable but incomplete: plan another measured increment or change contact. A moving part needs physical settling, not API thinking time.'),
    card('rotate_control', 'Turn a knob or lever to change a setting or activate an appliance.',
         ['operate_joint', 'run_manipulation', 'plan_segment'],
         'Exact control geom/joint, axis, limits, current value, intended direction and native activation rule.',
         'Establish suitable pad contact and apply a bounded angular change. Read the resulting native setting; keep unrelated controls unchanged.',
         'Distinguish physical joint units from normalized temperature/timer values and on/off state. Respect the episode-specific relative target.',
         'If contact slips or the value stalls, revise the contact/orientation and increment. Do not keep rotating from an assumed initial value.'),
    card('press_control', 'Press a measured button or contact-triggered switch.',
         ['run_manipulation', 'plan_segment', 'run_program'],
         'Exact button body/geom, surface normal, travel axis if present, limits and native switch state.',
         'Approach the actual button face, apply a short contact displacement, release and inspect state. Use only intended finger contact.',
         'The native switch flag is evidence; geometric proximity is not. Avoid a second press if it would toggle off.',
         'If not activated, revise pad-to-button alignment or displacement using measured contact evidence; do not whitelist the whole appliance.'),
    card('remove_free_lid', 'Remove a detachable lid and leave it stably supported away from its source.',
         ['run_pick_place', 'plan_segment'],
         'Determine free lid versus hinged part from native joints; lid grasp geometry, clearance above source and destination support.',
         'Establish grasp, lift clear of the source rim, carry to a measured support, place, release, retreat. Use hinged_fixture instead if the part is joint-constrained.',
         'Removal alone is insufficient when the native predicate requires support contact and gripper separation.',
         'If caught on the rim, revise the measured clearance/grasp; if dropped, replan from current pose rather than replay the original approach.'),
    card('coupled_controls', 'Adjust one property while preserving another active property, such as temperature while water stays on.',
         ['operate_joint', 'plan_segment'],
         'All relevant control axes and native state fields; current and desired property plus the invariant to preserve.',
         'Select the axis controlling the requested property. Apply bounded increments while tracking the coupled state; preserve or restore the required invariant before finishing.',
         'All conjuncts of the native goal must hold together, not just the adjusted property.',
         'If the invariant changed, use measured state to restore it and revise the coupling-aware motion. Do not assume independent axes.'),
]}

# Coverage evidence, not used to select a skill or provide task trajectories.
TASK_SOURCES = {
    'CloseCabinet': ('kitchen_doors.py', 'hinged_fixture'),
    'OpenFridge': ('kitchen_doors.py', 'hinged_fixture'),
    'OpenOven': ('kitchen_doors.py', 'hinged_fixture'),
    'CloseDishwasher': ('kitchen_doors.py', 'hinged_fixture'),
    'OpenToasterOvenDoor': ('kitchen_doors.py', 'hinged_fixture'),
    'CloseStandMixerHead': ('kitchen_stand_mixer.py', 'hinged_fixture'),
    'CloseDrawer': ('kitchen_drawer.py', 'slide_fixture'),
    'CloseFridgeDrawer': ('kitchen_drawer.py', 'slide_fixture'),
    'AdjustToasterOvenTemperature': ('kitchen_toaster_oven.py', 'rotate_control'),
    'TurnOnToasterOven': ('kitchen_toaster_oven.py', 'rotate_control'),
    'TurnOnStove': ('kitchen_stove.py', 'rotate_control'),
    'AdjustWaterTemperature': ('kitchen_sink.py', 'coupled_controls'),
    'TurnOnBlender': ('kitchen_blender.py', 'press_control'),
    'OpenBlenderLid': ('kitchen_blender.py', 'remove_free_lid'),
    'CoffeeServeMug': ('kitchen_coffee.py', 'transfer_object'),
    **{name: ('kitchen_pick_place.py', 'transfer_object') for name in (
        'PickPlaceCounterToCabinet', 'PickPlaceCounterToSink',
        'PickPlaceCounterToMicrowave', 'PickPlaceMicrowaveToCounter',
        'PickPlaceCounterToOven', 'PickPlaceFridgeDrawerToShelf',
        'PickPlaceCounterToBlender', 'CheesyBread', 'MakeIcedCoffee', 'PackDessert')},
}


def skill_index():
    return [dict(id=s['id'], when=s['when']) for s in SKILLS.values()]


def read_skill(name):
    if name not in SKILLS:
        return {'error': 'Unknown skill', 'available_skills': skill_index()}
    return {'skill': deepcopy(SKILLS[name]), 'authority': 'advisory only; not a validated trajectory',
            'contract': 'Choose all bodies, targets, poses and parameters from current measurements. '
                        'Use existing tools; native dry-run and final data validation remain mandatory.'}

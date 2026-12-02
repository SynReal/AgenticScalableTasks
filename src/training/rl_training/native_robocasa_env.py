"""Original RoboCasa classes with native task state, not snapshot predicates."""
import copy
import hashlib
import inspect
import json
from pathlib import Path

import mujoco
import numpy as np
import robosuite
import robocasa  # register the original task classes
from robosuite.controllers import load_composite_controller_config
from robosuite.utils import transform_utils as transforms


def json_value(value):
    if isinstance(value, np.ndarray): return value.tolist()
    if isinstance(value, np.generic): return value.item()
    if isinstance(value, dict): return {str(k): json_value(v) for k,v in value.items()}
    if isinstance(value, (tuple,list)): return [json_value(v) for v in value]
    if value is None or isinstance(value,(str,int,float,bool)): return value
    raise TypeError(type(value).__name__)


def resolve_native_object_group(value):
    """Resolve portable local object-instance references at runtime."""
    if isinstance(value, str) and value.startswith('objects/'):
        # The RoboCasa registry compares path strings, not inode identity. Keep its assets symlink.
        return str(Path(robocasa.__file__).absolute().parent / 'models/assets' / value)
    return value


def portable_fields(obj):
    """Snapshot scalar/container task state; native object references stay native.

    Includes fixture switches, counters, flags, task-stage sets and RNG. No
    introspective success approximation: original methods consume these fields.
    """
    def portable(value):
        if value is None or isinstance(value,(str,int,float,bool,np.generic)): return True
        if isinstance(value,np.ndarray): return value.dtype.kind in 'biufSU'
        if isinstance(value,(list,tuple,set)): return all(portable(v) for v in value)
        if isinstance(value,dict): return all(portable(k) and portable(v) for k,v in value.items())
        return False
    return {k:copy.deepcopy(v) for k,v in vars(obj).items() if portable(v)}


def task_entity_references(native):
    """Resolve actual entity identity, including task attributes outside fixture_refs.

    Do not infer goals from class/name keywords or expose every fixture as a target.
    """
    fixtures = {id(v): v.name for v in getattr(native, 'fixtures', {}).values()}
    objects = {id(v): v.root_body for v in getattr(native, 'objects', {}).values()}
    found = {'fixtures': {}, 'objects': {k:v.root_body for k,v in getattr(native, 'objects', {}).items()}}
    def visit(value, label, depth=0):
        for kind, registry in (('fixtures', fixtures), ('objects', objects)):
            if id(value) in registry:
                found[kind][label] = registry[id(value)]
                return
        if depth < 2:
            if isinstance(value, dict):
                for k,v in value.items(): visit(v, f'{label}.{k}', depth+1)
            elif isinstance(value, (tuple,list)):
                for i,v in enumerate(value): visit(v, f'{label}.{i}', depth+1)
    for k,v in getattr(native, 'fixture_refs', {}).items(): visit(v, k)
    for k,v in vars(native).items():
        if k not in {'fixtures','objects','fixture_refs','sim','robots','model','object_cfgs',
                     'fixture_cfgs','fxtr_placements','object_placements'}:
            visit(v, k)
    return found


def capture_fixture_placements(native):
    """Copy RoboCasa's sampled placements, which get_ep_meta() does not serialize."""
    return {name: (np.array(pos, copy=True), np.array(quat, copy=True))
            for name, (pos, quat, _) in native.fxtr_placements.items()}


def pin_probe_object_order(probe, owner_order, metadata):
    """Rebuild native indices without reordering placement dependencies."""
    placement_order = tuple(cfg.get('name') for cfg in metadata.get('object_cfgs', ()))
    if (placement_order == owner_order or len(placement_order) != len(owner_order)
            or set(placement_order) != set(owner_order)):
        # No proven permutation (e.g. a custom task). Keep its native rebuild;
        # the compiled-identity gate still decides whether state may be moved.
        return
    create_objects = probe._create_objects

    def create_in_owner_order():
        # RoboCasa can merge an object *before* creating its sampled container,
        # but serializes the container first so its placement can be referenced.
        cfgs = probe._ep_meta['object_cfgs']
        by_name = {cfg['name']: cfg for cfg in cfgs}
        probe._ep_meta['object_cfgs'] = [by_name[name] for name in owner_order]
        try:
            result = create_objects()
        finally:
            probe._ep_meta['object_cfgs'] = cfgs
        if tuple(probe.objects) != owner_order:
            raise ValueError('Native probe did not reproduce owner object order')
        built = {cfg['name']: cfg for cfg in probe.object_cfgs}
        probe.object_cfgs = [built[name] for name in placement_order]
        return result

    probe._create_objects = create_in_owner_order


def pin_probe_fixture_placements(probe, placements):
    """Replay fixture placement before native reference binding and XML compilation."""
    setup_references = probe._setup_kitchen_references

    def restore_references():
        if probe.fxtr_placements.keys() != placements.keys():
            raise ValueError('Native probe sampled a different fixture set')
        for name, (pos, quat) in placements.items():
            fixture = probe.fxtr_placements[name][2]
            position, quaternion = pos.copy(), quat.copy()
            fixture.set_pos(position)
            fixture.set_euler(transforms.mat2euler(transforms.quat2mat(
                transforms.convert_quat(quaternion, 'xyzw'))))
            probe.fxtr_placements[name] = (position, quaternion, fixture)
        return setup_references()

    probe._setup_kitchen_references = restore_references


def native_model_identity(env):
    """Identify the compiled physics model regardless of XML or MJB loading.

    A cache hit may have no source XML, or MuJoCo's last XML may describe a
    different model. Hash the same compiled fields for both paths, excluding
    asset path offsets and random colours on invisible collision geoms.
    """
    model = env.sim.model._model
    digest = hashlib.sha256(b'compiled-mujoco-model-v1\0')
    digest.update(len(model.names).to_bytes(8, 'little'))
    digest.update(model.names)

    def add(key, value):
        array = np.asarray(value)
        digest.update(repr((key, array.dtype.str, array.shape)).encode('ascii') + b'\0')
        digest.update(memoryview(np.ascontiguousarray(array).reshape(-1)).cast('B'))

    prefixes = ('name_', 'body_', 'jnt_', 'dof_', 'geom_', 'site_', 'actuator_', 'tendon_',
                'wrap_', 'eq_', 'pair_', 'exclude_', 'bvh_', 'mesh_', 'hfield_', 'flex_',
                'flexedge_', 'sensor_', 'plugin_', 'numeric_')
    for key in sorted(dir(model)):
        if (key.startswith(prefixes) and not key.endswith('_pathadr')) or key in ('qpos0', 'qpos_spring', 'plugin'):
            value = getattr(model, key)
            if isinstance(value,np.ndarray) and value.dtype.kind in 'biuf':
                if key == 'geom_rgba':
                    value = value[model.geom_group != 0]
                add(key, value)
    for key in sorted(dir(model.opt)):
        value = getattr(model.opt, key)
        if isinstance(value, (int, float, np.number, np.ndarray)):
            add('opt.' + key, value)
    return digest.hexdigest()


class NativeRoboCasaEnv:
    @classmethod
    def attach(cls, native):
        """Borrow an already reset authoritative environment; never reset it."""
        result = cls.__new__(cls)
        result.native = native
        result.task_name = type(native).__name__
        result.data_quality = {'visualTextures':'native-source-assets', 'trainingVisualsVerified':False,
                               'source':'attached formal native runtime; data validation pending'}
        result.predicate_bindings = {'nativeClass': type(native).__module__ + '.' + type(native).__name__,
                                    **task_entity_references(native)}
        result.admission={'category':getattr(native,'_synreal_task_category','unknown'),
                          'source':{'instruction':(native.get_ep_meta() or {}).get('lang','')}}
        result.native_task_state=result.capture_task_state()
        # Attached formal runs may only retain a compiled MJB, not source XML.
        # Physics validation operates on the live model and its compiled digest.
        result.xml = ''
        result.reset_identity = native_model_identity(native)
        return result

    def __init__(self, directory, *, images=False):
        self.directory=Path(directory)
        self.admission=json.loads((self.directory/'admission.json').read_text())
        config=dict(self.admission['config'])
        config.pop('split',None); config.pop('render_onscreen',None)
        config.pop('hard_reset',None)
        if 'obj_groups' in config:
            config['obj_groups'] = resolve_native_object_group(config['obj_groups'])
        config.update(controller_configs=load_composite_controller_config(controller=None,robot='PandaOmron'),
                      renderer='mujoco',control_freq=20,ignore_done=True,
                      camera_names=['robot0_agentview_left','robot0_agentview_right','robot0_eye_in_hand'])
        self.native=robosuite.make(**config)
        self.native.hard_reset=False
        self.task_name=self.admission['taskClass']
        self.data_quality={'visualTextures':'native-source-assets','trainingVisualsVerified':True,
                           'source':'original native task constructor; dependencies fetched verbatim'}
        self.predicate_bindings={}
        self.xml=''
        self.reset_identity=None

    def __getattr__(self,name):
        return getattr(object.__getattribute__(self,'native'),name)

    def reset(self):
        obs=self.native.reset()
        self.xml=self.sim.model.get_xml()
        identity=native_model_identity(self.native)
        self.reset_identity=identity
        self.conversion={'environment':{'taskName':self.task_name,'layoutId':int(self.layout_id),
            'styleId':int(self.style_id),'description':self.native.get_ep_meta()['lang']}}
        # References are native semantic entities, never a generated trajectory.
        self.predicate_bindings={'nativeClass':type(self.native).__module__+'.'+type(self.native).__name__,
            **task_entity_references(self.native)}
        return obs

    def capture_task_state(self):
        return {'task':portable_fields(self.native),
                'fixtures':{k:portable_fields(v) for k,v in self.native.fixtures.items()},
                'rng':copy.deepcopy(self.native.rng.bit_generator.state)}

    def restore_task_state(self,state):
        for k,v in state['task'].items(): setattr(self.native,k,copy.deepcopy(v))
        for name,values in state['fixtures'].items():
            for k,v in values.items(): setattr(self.native.fixtures[name],k,copy.deepcopy(v))
        self.native.rng.bit_generator.state=copy.deepcopy(state['rng'])

    def task_state_summary(self):
        # Primitive state fields include switch flags and task counters without
        # invoking heterogeneous fixture get_state(sim/env) signatures.
        return {'fixtures':{name:{k:json_value(v) for k,v in vars(f).items()
            if k.startswith('_') and (v is None or isinstance(v,(bool,int,float,np.generic)))}
            for name,f in self.native.fixtures.items()}}

    def get_ep_meta(self):
        try:
            predicate_source = inspect.getsource(type(self.native)._check_success)[:4000]
        except (OSError, TypeError):
            predicate_source = None
        return {**self.native.get_ep_meta(),'predicate_bindings':self.predicate_bindings,
                'native_success_condition_source': predicate_source,
                'task':self.task_name}

    def _check_success(self): return self.native._check_success()
    def step(self,action): return self.native.step(action)
    def close(self): return self.native.close()


class RLinfRehearsalEnv(NativeRoboCasaEnv):
    """Private probe only: mirror the native worker's post-step callbacks."""
    def step(self, action):
        result = self.native.step(action)
        # RLinf's venv worker reads success and metadata to fill info before
        # returning the step. Native task hooks can update counters or RNG.
        self.native._check_success()
        self.native.get_ep_meta()
        return result

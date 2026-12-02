"""Compact model-facing orientation, canonical matrix at the control boundary."""
import copy
import math

import numpy as np
from scipy.spatial.transform import Rotation


ORIENTATION = {
    'type': 'object', 'additionalProperties': False,
    'properties': {
        'reference': {'type': 'string', 'enum': ['initial_eef', 'world']},
        'rotvec_rad': {'type': 'array', 'items': {'type': 'number', 'minimum': -math.pi,
                                               'maximum': math.pi},
                       'minItems': 3, 'maxItems': 3},
    },
    'required': ['reference', 'rotvec_rad'],
}


def compact_orientation_tools(tools):
    """Preserve native/legacy schemas; change only the model-facing copy."""
    def visit(value):
        if isinstance(value, dict):
            value = {key: visit(item) for key, item in value.items()}
            properties = value.get('properties', {})
            if 'rotation_world' in properties:
                del properties['rotation_world']
                properties['orientation'] = copy.deepcopy(ORIENTATION)
                value['required'] = ['orientation' if k == 'rotation_world' else k
                                     for k in value['required']]
            return value
        if isinstance(value, list):
            return [visit(item) for item in value]
        return value
    return visit(tools)


def resolve_orientations(arguments, initial_rotation):
    """R_world = exp(rotvec_world) @ R_reference; choose no pose or task action."""
    def visit(value):
        if isinstance(value, list):
            return [visit(item) for item in value]
        if not isinstance(value, dict):
            return value
        result = {key: visit(item) for key, item in value.items() if key != 'orientation'}
        if 'orientation' not in value:
            return result
        if 'rotation_world' in value:
            raise ValueError('Specify orientation only, not two orientation representations')
        orientation = value['orientation']
        if not isinstance(orientation, dict):
            raise ValueError('orientation must contain reference and rotvec_rad')
        vector = np.asarray(orientation.get('rotvec_rad'), dtype=float)
        if vector.shape != (3,) or not np.isfinite(vector).all() or np.any(np.abs(vector) > math.pi + 1e-9):
            raise ValueError('rotvec_rad must be three finite radians in [-pi, pi]')
        reference = orientation.get('reference')
        if reference == 'initial_eef':
            base = np.asarray(initial_rotation, dtype=float)
            if base.shape != (3, 3) or not np.isfinite(base).all() or not np.allclose(
                    base.T @ base, np.eye(3), atol=1e-6) or np.linalg.det(base) < 0:
                raise ValueError('Measured initial EEF rotation is unavailable or invalid')
        elif reference == 'world':
            base = np.eye(3)
        else:
            raise ValueError('Unknown orientation reference')
        result['rotation_world'] = (Rotation.from_rotvec(vector).as_matrix() @ base).tolist()
        return result
    return visit(arguments)

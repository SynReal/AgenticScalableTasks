"""Show the authored RoboCasa surface for human-facing footage (same group as preview.glb)."""

VISUAL_GEOM_GROUP = 1


def recording_option():
    import mujoco

    option = mujoco.MjvOption()
    # Group 0 is used for contacts and group 2 includes controller targets.
    # Only change what the camera draws, never the model or the policy observation.
    option.geomgroup[:] = 0
    option.geomgroup[VISUAL_GEOM_GROUP] = 1
    option.sitegroup[:] = 0
    return option

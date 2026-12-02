"""Physical control skills for an authored two-Panda French-fridge to sink program.

Every waypoint is measured relative to live geometry. Only env.step() can
change the simulated world. Final success belongs to the native task monitor.
"""

import numpy as np
from nativeTaskProgram import fixture_door_joints
from scipy.spatial.transform import Rotation


def v(x):
    return np.round(np.asarray(x, dtype=float), 4).tolist()


def vec(x, n):
    x = np.asarray(x, dtype=float)
    assert x.shape == (n,) and np.isfinite(x).all()
    return x


def action(e, commands):
    result = []
    for r, c in zip(e.robots, commands):
        a = np.zeros(12)
        a[-1] = -1
        assert set(c) <= {"target", "grip", "base", "torso", "approach", "fingers"}
        sid = r.eef_site_id["right"]
        pose = e.sim.data.site_xmat[sid].reshape(3, 3)
        ctl = r.composite_controller.part_controllers["right"]
        base = ctl.origin_ori
        if "target" in c:
            a[:3] = base.T @ (vec(c["target"], 3) - e.sim.data.site_xpos[sid]) / 0.05
        if "approach" in c or "fingers" in c:
            z = vec(c["approach"], 3)
            y = vec(c["fingers"], 3)
            z = z / np.linalg.norm(z)
            x = np.cross(y, z)
            x = x / np.linalg.norm(x)
            goal = np.column_stack([x, np.cross(z, x), z])
            a[3:6] = base.T @ Rotation.from_matrix(goal @ pose.T).as_rotvec() / 0.5
        a[6] = c.get("grip", 0)
        a[7:10] = vec(c.get("base", [0, 0, 0]), 3)
        a[10] = c.get("torso", 0)
        if np.any(a[7:10]) and "target" not in c:
            a[-1] = 1
        assert np.isfinite(a).all()
        result.extend(np.clip(a, -1, 1))
    return np.array(result)


def tool_pose_for_object_pose(
    tool_position,
    tool_rotation,
    object_position,
    object_rotation,
    target_object_position,
    target_object_rotation,
):
    object_in_tool_rotation = tool_rotation.T @ object_rotation
    object_in_tool_position = tool_rotation.T @ (object_position - tool_position)
    target_tool_rotation = target_object_rotation @ object_in_tool_rotation.T
    target_tool_position = target_object_position - target_tool_rotation @ object_in_tool_position
    return target_tool_position, target_tool_rotation


A = np.array


def unit(x):
    return x / np.linalg.norm(x)


def mobile_translation(diff, axes, initial, current, reversed_axes):
    """Invert the native base controller's yaw-relative command in the saved slide-joint frame."""
    rotation = initial[:2, :2].T @ current[:2, :2]
    slide = np.linalg.solve(axes, diff)
    return (rotation @ slide)[::-1] if reversed_axes else rotation.T @ slide


class PhysicalSkills:
    def __init__(self, e, on_step=None):
        self.on_step = on_step
        self.e = e
        self.d = e.sim.data
        self.m = e.sim.model
        self.i = 0
        self.actions = []
        self.events = []
        self.placementTrace = []
        self.laststage = 0
        self.success = False
        self.f = e.program_fixtures["fridge1"]
        self.s = e.program_fixtures["sink1"]
        self.apple_body = e.obj_body_id["apple1"]
        self.initial_object_rotation = self.object_rotation()
        self.pick_approach_pitch = 0.42
        self.j = fixture_door_joints(self.f)
        self.single = (len(self.j) == 1 and self.j[0].endswith("_fridge_door_joint")
                       and type(self.f).__name__ == "FridgeSideBySide")
        if self.e.action_dim != 24 or not (self.single or len(self.j) == 2
                and "left" in self.j[0] and "right" in self.j[1]):
            raise ValueError("Unsupported door or robot control layout")
        self.g = [
            self.m.geom_name2id(n.replace("_joint", "_handle_main")) for n in self.j
        ]
        self.p0 = [self.d.geom_xpos[g].copy() for g in self.g]
        if self.single:
            # Aim at the upper straight section of the vertical handle, clear of its mounts.
            self.p0[0][2] += 0.055
        self.anchors = [
            self.d._data.xanchor[self.m.joint_name2id(n)].copy() for n in self.j
        ]
        self.ax = [self.d._data.xaxis[self.m.joint_name2id(n)].copy() for n in self.j]
        if self.single:
            # The freezer has its own door. Only the fresh-food joint is an authored target.
            rotation = self.d.body_xmat[self.m.body_name2id(self.f.root_body)].reshape(3, 3)
            self.out = rotation @ A([0., -1., 0.])
            self.right = np.cross([0, 0, 1], self.out)
            self.mid = self.p0[0].copy()
            self.latch_side = -self.right * np.sign((self.anchors[0] - self.mid) @ self.right)
            return
        self.out = unit(self.p0[0] - self.anchors[0] + self.p0[1] - self.anchors[1])
        self.out[2] = 0
        self.out = unit(self.out)
        self.right = unit(self.anchors[1] - self.anchors[0])
        self.mid = (self.p0[0] + self.p0[1]) / 2

    def pos(self, i):
        return self.d.site_xpos[self.e.robots[i].eef_site_id["right"]].copy()

    def base(self, i):
        return (
            self.e.robots[i]
            .composite_controller.part_controllers["right"]
            .origin_pos.copy()
        )

    def apple(self):
        return self.d.body_xpos[self.apple_body].copy()

    def torso_command(self, target_height, gain=6):
        return float(
            np.clip((target_height - self.base(1)[2]) * gain, -0.5, 0.5)
        )

    def object_rotation(self):
        return Rotation.from_quat(np.roll(self.d.body_xquat[self.apple_body], -1)).as_matrix()

    def object_pose_command(self, object_position, object_rotation):
        tool_site = self.e.robots[1].eef_site_id["right"]
        target, orientation = tool_pose_for_object_pose(
            self.pos(1),
            self.d.site_xmat[tool_site].reshape(3, 3),
            self.apple(),
            self.object_rotation(),
            object_position,
            object_rotation,
        )
        return {
            "target": target,
            "approach": orientation[:, 2],
            "fingers": orientation[:, 1],
            "grip": 1,
        }

    def angles(self):
        return [float(self.d.get_joint_qpos(j)) for j in self.j]

    def snap(self):
        return {
            "insideSink": bool(
                self.e._program_predicate(
                    {"op": "inside", "object": "apple1", "fixture": "sink1"}
                )
            ),
            "insideFridge": bool(
                self.e._program_predicate(
                    {"op": "inside", "object": "apple1", "fixture": "fridge1"}
                )
            ),
            "step": self.i,
            "stage": self.e.program_monitor.stage,
            "doorAngles": v(self.angles()),
            "hand": [v(self.pos(i)) for i in range(2)],
            "base": [v(self.base(i)) for i in range(2)],
            "apple": v(self.apple()),
            "appleQuaternionWxyz": v(self.d.body_xquat[self.apple_body]),
            "torsoHeight": float(self.base(1)[2]),
            "held": bool(
                self.e._program_predicate(
                    {"op": "grasped", "robot": "robot1", "object": "apple1"}
                )
            ),
        }

    def note(self, msg):
        self.events.append([msg, self.snap()])

    def tick(self, c0, c1):
        a = action(self.e, [c0, c1])
        _, _, done, _ = self.e.step(a)
        self.i += 1
        self.actions.append(a.copy())
        ok = bool(self.e._check_success())
        if self.laststage != self.e.program_monitor.stage:
            self.note("stage")
            self.laststage = self.e.program_monitor.stage
        if self.on_step:
            self.on_step(self)
        self.success = ok
        if done:
            raise RuntimeError("horizon")

    def drive(self, i, xy, gain=5):
        r = self.e.robots[i]
        ori = r.composite_controller.part_controllers["right"].origin_ori
        diff = A(xy)[:2] - self.base(i)[:2]
        body = ori[:2, :2].T @ diff
        if self.single:
            ctl = r.composite_controller.part_controllers["base"]
            axes = self.d._data.xaxis[ctl.joint_index[:2], :2].T
            body = mobile_translation(diff, axes, ctl.init_ori, ctl.get_base_pose()[1],
                                      ctl._check_forward_joint_reversed())
        return [*np.clip(body * gain, -1, 1), 0.0]

    def approach_shelf(self, apple):
        # Clear the cabinet before crossing the fridge face. Driving diagonally from the
        # saved parking pose wedges the mobile base against the neighbouring counter.
        normal = self.out
        start = self.base(1).copy()
        stand = apple + normal * 0.64 + self.latch_side * 0.24
        clear = stand + normal * 0.52
        first = start + normal * max(0.0, (clear - start) @ normal)
        for goal in (first, clear):
            for _ in range(150):
                ori = self.e.robots[1].composite_controller.part_controllers["right"].origin_ori
                forward = ori[:, 0]
                yaw = np.arctan2(np.cross(forward, -normal)[2], forward @ -normal)
                drive = self.drive(1, goal)
                drive[2] = float(np.clip(yaw, -0.65, 0.65))
                self.tick({}, {"base": drive, "grip": -1})
                if np.linalg.norm((goal - self.base(1))[:2]) < 0.045 and abs(yaw) < 0.10:
                    break
            self.note("shelf-navigation")
        # Orient the wrist in free space before entering the shelf opening.
        # Rotating a folded arm after driving up to the cabinet sweeps its fingers overhead.
        sid = self.e.robots[1].eef_site_id["right"]
        start_rot = Rotation.from_matrix(self.d.site_xmat[sid].reshape(3, 3))
        z = unit(-normal - [0, 0, self.pick_approach_pitch])
        x = unit(np.cross([0, 0, 1], z))
        end_rot = Rotation.from_matrix(np.column_stack((x, np.cross(z, x), z)))
        delta = (end_rot * start_rot.inv()).as_rotvec()
        pos0 = self.pos(1)
        target = self.base(1) - normal * 0.50
        target[2] = apple[2] + 0.01
        for n in range(100):
            t = min((n + 1) / 80, 1)
            rot = (Rotation.from_rotvec(t * delta) * start_rot).as_matrix()
            self.tick({}, {"target": pos0 + t * (target - pos0), "approach": rot[:, 2],
                           "fingers": rot[:, 1], "torso": self.torso_command(apple[2] - 0.46), "grip": -1})
        self.note("wrist-ready")
        for _ in range(140):
            waypoint = self.base(1) - normal * 0.49 - self.latch_side * 0.14
            waypoint[2] = apple[2] + 0.012
            self.tick({}, {"base": self.drive(1, stand), "target": waypoint, "approach": z,
                           "fingers": [0, 0, 1], "grip": -1})
            if np.linalg.norm((stand - self.base(1))[:2]) < 0.035:
                break

    def door(self, k):
        start = self.angles()[k]

        def rot(t):
            return Rotation.from_rotvec(self.ax[k] * t).as_matrix()

        # local grasp orientation follows the door. Gripper pad separation is tool X.
        def grip(t, offset=0, opened=False, base=None):
            t = min(t, 1.68)
            u = rot(t) @ self.out
            target = (
                self.anchors[k] + rot(t) @ (self.p0[k] - self.anchors[k]) + u * offset
            )
            cmd = {
                "target": target,
                "approach": -u,
                "fingers": [0, 0, 1],
                "grip": -1 if opened else 1,
            }
            if base is not None:
                cmd["base"] = self.drive(0, base)
            return cmd

        if self.single:
            for _ in range(80):
                self.tick(grip(start, 0.075, True, self.p0[k] + self.out * 0.50), {})
        for n, dist, opened in [
            (22, 0.067, True),
            (25, -0.009, True),
            (20, -0.004, False),
        ]:
            for _ in range(n):
                self.tick(grip(start, dist, opened), {})
        self.note("latch" + str(k))
        for _ in range(220 if self.single else 145):
            th = self.angles()[k]
            if th >= 1.55:
                break
            handle = self.d.geom_xpos[self.g[k]]
            self.tick(grip(th + 0.20, 0, False, handle + self.out * 0.40), {})
        self.note("pull" + str(k))
        th = self.angles()[k]
        end = self.d.geom_xpos[self.g[k]].copy()
        clear = end + self.out * 0.32
        for _ in range(12):
            self.tick(grip(th, 0.003, True), {})
        for _ in range(50):
            self.tick(
                {
                    "target": clear,
                    "base": self.drive(0, clear + self.out * 0.34),
                    "grip": -1,
                },
                {},
            )
        pre = self.mid + self.out * 0.34
        for _ in range(45):
            self.tick(
                {
                    "target": pre,
                    "base": self.drive(0, pre + self.out * 0.34),
                    "approach": -self.out,
                    "fingers": [0, 0, 1],
                    "grip": -1,
                },
                {},
            )
        for _ in range(35):
            self.tick(
                {
                    "target": self.mid + self.out * 0.19,
                    "base": self.drive(0, self.mid + self.out * 0.41),
                    "approach": -self.out,
                    "fingers": [0, 0, 1],
                    "grip": -1,
                },
                {},
            )
        self.note("release" + str(k))

    def open(self):
        if self.single:
            self.door(0)
            if self.angles()[0] > 0.04 and self.angles()[0] < 1.42:
                self.push(0)
            if self.e.program_monitor.stage != 1:
                raise RuntimeError("Fresh-food door was not opened by robot0")
            return
        self.door(1)
        self.door(0)
        self.push(1)
        self.push(0)
        if self.e.program_monitor.stage != 1:
            raise RuntimeError("Both doors did not open")

    def held(self):
        return bool(
            self.e._program_predicate(
                {"op": "grasped", "object": "apple1", "robot": "robot1"}
            )
        )

    def pick(self):
        park = self.mid + self.out * 0.68 + self.right * 1.20
        for n in range(105):
            b = self.mid + self.out * 0.68 if n < 32 else park
            self.tick({"base": self.drive(0, b), "grip": -1}, {})
        self.note("park0")
        apple = self.apple()
        if self.single:
            self.approach_shelf(apple)
        pick_height = float(np.clip(apple[2] - 0.38, 0.82, 1.18)) if self.single else 0.90
        for n in range(170):
            offset = 0.96 if n < 40 else 0.78 if n < 85 else 0.67
            b = apple + self.out * offset + (self.latch_side * 0.24 if self.single else 0)
            dest = apple + self.out * (0.42 if n < 75 else 0.14)
            self.tick(
                {},
                {
                    "base": self.drive(1, b),
                    "target": dest + [0, 0, 0.013],
                    "approach": -self.out,
                    "fingers": [0, 0, 1],
                    "grip": -1,
                    **({"torso": self.torso_command(pick_height)} if self.single else {}),
                },
            )
        self.note("approach-apple")
        padids = [
            self.m.geom_name2id(f"gripper1_right_finger{i}_pad_collision")
            for i in (1, 2)
        ]

        def pads():
            return self.d.geom_xpos[padids].mean(axis=0)

        pitch = self.pick_approach_pitch
        ori = -self.out - [0, 0, pitch]
        fixed = self.apple()
        for n in range(145):
            offset = 0.67
            p = self.apple() if n < 108 else fixed
            waypoint = p + self.out * (0.105 * max(0, 1 - n / 70)) + [0, 0, -0.011]
            target = self.pos(1) + 1.5 * (waypoint - pads())
            if n == 107:
                fixed = (
                    p.copy()
                )  # Latch the measured fruit position immediately before closing.
            self.tick(
                {},
                {
                    "base": self.drive(1, apple + self.out * offset + (self.latch_side * 0.24 if self.single else 0)),
                    "target": target,
                    "approach": ori,
                    "fingers": [0, 0, 1],
                    "torso": self.torso_command(pick_height),
                    "grip": -1 if n < 108 else 1,
                },
            )

        self.note("grasp-apple")

        if not self.held():
            raise RuntimeError("Apple was not securely grasped")

    def extract(self):
        ori = -self.out - [0, 0, self.pick_approach_pitch]
        initial = self.pos(1)
        base0 = self.base(1)
        for n in range(170):
            delta = min(0.90, 0.006 * max(0, n - 16))
            dst = initial + self.out * delta + [0, 0, min(n * 0.002, 0.035)]
            self.tick(
                {},
                {
                    "base": self.drive(1, base0 + self.out * delta),
                    "target": dst,
                    "approach": ori,
                    "fingers": [0, 0, 1],
                    "grip": 1,
                },
            )
            if n in [16, 58, 110]:
                self.note("lift/carry")
        self.note("extracted")
        if self.e.program_monitor.stage != 3 or not self.held():
            raise RuntimeError("Apple was not extracted in the grasp")

    def basin(self):
        opts = []
        for name in self.s.get_reset_region_names():
            if name not in self.s._regions:
                continue
            reg = self.s._regions[name]
            g = self.m.geom_name2id(reg["elem"].get("name"))
            opts.append((self.d.geom_xpos[g].copy(), self.m.geom_size[g].copy()))
        if self.single:
            # Both bowls satisfy "inside sink"; prefer clearance for the whole
            # fruit and gripper over a marginally shorter route to a drain bowl.
            center, size = max(opts, key=lambda pair: min(pair[1][:2]))
            self.basin_floor = center[2] - size[2]
            return center
        return min(opts, key=lambda pair: np.linalg.norm(self.base(1)[:2] - pair[0][:2]))[0]

    def carry(self):
        center = self.basin()
        ori = -self.out - [0, 0, 0.42]
        dest = center - self.out * 0.68

        # Retract with payload before yawing in the aisle.
        for n in range(60):
            b = self.base(1)
            dst = b + self.out * (-0.37) + [0, 0, 0.29]
            self.tick(
                {},
                {"target": dst, "approach": ori, "fingers": [0, 0, 1], "grip": 1},
            )
        self.note("fold")
        # Turn arm/base together with a compact forward reach.
        for n in range(180):
            r = self.e.robots[1].composite_controller.part_controllers["right"]
            forward = r.origin_ori[:, 0]
            yaw = np.arctan2(np.cross(forward, self.out)[2], forward @ self.out)
            b = self.base(1)
            self.tick(
                {},
                {
                    "target": b + forward * 0.37 + [0, 0, 0.29],
                    "approach": forward - [0, 0, 0.42],
                    "fingers": [0, 0, 1],
                    "grip": 1,
                    "base": [0, 0, float(np.clip(yaw * 1.4, -0.65, 0.65))],
                },
            )
            if abs(yaw) < 0.02:
                break
        self.note("turned")
        for n in range(145):
            b = self.base(1)
            dst = b + self.out * 0.39 + [0, 0, 0.30]
            self.tick(
                {},
                {
                    "base": self.drive(1, dest),
                    "target": dst,
                    "approach": self.out - [0, 0, 0.42],
                    "fingers": [0, 0, 1],
                    "grip": 1,
                },
            )
        self.note("above-side")
        for n in range(120):
            target = self.pos(1) + (center + [0, 0, 0.29] - self.apple()) * 1.1
            self.tick(
                {},
                {
                    "base": self.drive(1, dest),
                    "target": target,
                    "approach": self.out - [0, 0, 0.7],
                    "fingers": [0, 0, 1],
                    "grip": 1,
                },
            )
        self.note("over-basin")
        if not self.held():
            raise RuntimeError("Apple was not held at the basin")
        self.delivery_center = center

    def place(self):
        from robocasa.utils import object_utils as OU

        if self.single:
            self.place_in_wide_basin()
            return
        # Tilt about a horizontal axis: the fruit can turn freely around gravity.
        # Command opening while both pads still hold it and its projection is over the basin.
        start = self.apple()
        start_rotation = Rotation.from_matrix(self.object_rotation())
        up = start_rotation.as_matrix()[:, 2]
        vertical = np.array([0., 0., 1.])
        axis = np.cross(up, vertical)
        sine = np.linalg.norm(axis)
        if sine < 1e-8:
            raise ValueError("Unsupported initial placement attitude")
        tilt = np.arctan2(sine, up @ vertical)
        correction = Rotation.from_rotvec(axis / sine * tilt * 1.5)
        goal = self.delivery_center + [0, 0, 0.065]
        for n in range(76):
            t = (n + 1) / 110
            t = t * t * (3 - 2 * t)
            rotation = Rotation.from_rotvec(correction.as_rotvec() * t) * start_rotation
            command = self.object_pose_command(start + (goal - start) * t, rotation.as_matrix())
            command["torso"] = self.torso_command(0.75)
            self.tick({}, command)
            if not self.held():
                raise RuntimeError("Lost the apple before the commanded release")
        if np.linalg.norm((self.apple() - self.delivery_center)[:2]) > 0.05:
            raise RuntimeError("Object is not over the basin; refusing to release")
        self.release = self.snap()
        release_target = self.pos(1)
        stable = 0
        for n in range(90):
            self.tick({}, {"target": release_target + [0, 0, min(0.12, n * 0.004)], "grip": -1})
            self.placementTrace.append(self.snap())
            stable = stable + 1 if self.success and not self.held() else 0
        self.settled_sink_contact = bool(OU.check_obj_fixture_contact(self.e, "apple1", self.s))
        if stable < 20 or not self.settled_sink_contact:
            raise RuntimeError("Released apple did not settle inside the basin in physical contact")
        self.settled_steps = stable
        self.note("released")

    def place_in_wide_basin(self):
        from robocasa.utils import object_utils as OU

        start, orientation = self.apple(), self.object_rotation()
        # This apple mesh rests on its local +X side. Roll onto that support
        # face in the grip, then lower to the measured floor before opening.
        up = -orientation[:, 0]
        cross = np.cross(up, [0, 0, 1])
        sine = np.linalg.norm(cross)
        tilt = cross / max(sine, 1e-8) * np.arctan2(sine, up[2])
        goal = self.delivery_center.copy()
        goal[2] = self.basin_floor + 0.052
        for n in range(240):
            t = min(1., (n + 1) / 165)
            t = t * t * (3 - 2*t)
            rot = Rotation.from_rotvec(tilt * min(1., (n + 1) / 90)).as_matrix() @ orientation
            cmd = self.object_pose_command(start + t * (goal - start), rot)
            cmd.update(torso=self.torso_command(0.73), base=self.drive(1, self.delivery_center - self.out * 0.54))
            self.tick({}, cmd)
            if not self.held():
                raise RuntimeError("Lost the apple before the commanded release")
        self.release = self.snap()
        if not self.release["insideSink"] or np.linalg.norm(self.apple() - goal) > 0.04:
            raise RuntimeError("Apple did not reach the intended low release pose inside the basin")
        target = self.pos(1)
        rot = self.d.site_xmat[self.e.robots[1].eef_site_id["right"]].reshape(3, 3).copy()
        stable = 0
        for n in range(100):
            self.tick({}, {"target": target + [0, 0, min(0.14, max(0, n-10)*0.004)],
                           "approach": rot[:, 2], "fingers": rot[:, 1], "grip": -1})
            sample = self.snap()
            self.placementTrace.append(sample)
            stable = stable + 1 if self.success and sample["insideSink"] and not sample["held"] else 0
        self.settled_sink_contact = bool(OU.check_obj_fixture_contact(self.e, "apple1", self.s))
        if stable < 20 or not self.settled_sink_contact:
            raise RuntimeError("Released apple did not settle in physical contact inside the basin")
        self.settled_steps = stable
        self.note("released")

    def push(self, k):
        sign = 1 if k else -1
        if self.single:
            sign = np.sign((self.anchors[k] - self.mid) @ self.right)
        direction = self.right * sign
        anchor = self.anchors[k]
        b = self.mid + self.out * 0.48 + direction * 0.13
        for delta, n in [(-0.14, 30), (-0.06, 20), (0.05, 25), (0.17, 35)]:
            for t in range(n):
                th = self.angles()[k]
                rot = Rotation.from_rotvec(self.ax[k] * th).as_matrix()
                radial = self.p0[k] - anchor
                radial = radial - self.out * (self.out @ radial)
                target = anchor + rot @ (radial * 0.80 + self.out * delta)
                self.tick(
                    {
                        "target": target,
                        "base": self.drive(0, b),
                        "approach": -self.out,
                        "fingers": [0, 0, 1],
                        "grip": 1,
                    },
                    {},
                )
            self.note("push" + str(k) + " " + str(delta))
        clear = anchor + self.out * 0.29 - direction * 0.22
        for _ in range(35):
            self.tick({"target": clear, "base": self.drive(0, b), "grip": -1}, {})
        self.note("clear")

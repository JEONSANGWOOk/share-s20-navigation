"""Manufacturer M20 locomotion policy running on its MuJoCo physical model."""

import math
import sys

import numpy as np

from robot_profile import M20_DIR, ROOT
from charging_dock import DOCK_BODY_OFFSET, DOCK_SIZE


PACKAGE_DIR = ROOT / ".vendor" / "m20-physics"
MJCF = M20_DIR / "M20_mjcf" / "mjcf" / "M20.xml"
POLICY = M20_DIR / "policy.onnx"
LEGS = ("fl", "fr", "hl", "hr")
JOINTS = [f"{leg}_{joint}_joint" for leg in LEGS for joint in ("hipx", "hipy", "knee")]
JOINTS += [f"{leg}_wheel_joint" for leg in LEGS]
NEUTRAL = np.array([0., -.3, .6] * 2 + [0., .3, -.6] * 2 + [0.] * 4)
SEATED_LEGS = np.array([0., -1.05, 2.45] * 2 + [0., 1.05, -2.45] * 2)
ACTION_SCALE = np.array([.125, .25, .25] * 4 + [5.] * 4)


class M20Dynamics:
    def __init__(self):
        if str(PACKAGE_DIR) not in sys.path:
            sys.path.append(str(PACKAGE_DIR))
        import mujoco
        import onnxruntime

        self.mj = mujoco
        spec = mujoco.MjSpec.from_file(str(MJCF))
        dock = spec.worldbody.add_body(name="charging_dock", mocap=True, pos=[100., 100., 0.])
        dock.add_geom(name="dock_contact", type=mujoco.mjtGeom.mjGEOM_BOX,
                      size=[value / 2. for value in DOCK_SIZE], pos=[0., 0., DOCK_SIZE[2] / 2.],
                      contype=2, conaffinity=0)
        for geom in spec.body("base_link").geoms:
            if geom.contype == 1:
                geom.conaffinity |= 2
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        self.model.opt.timestep = .005
        self.default_solver = self.model.opt.solver
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.policy = onnxruntime.InferenceSession(str(POLICY), options, providers=["CPUExecutionProvider"])
        joint_ids = [self.model.joint(name).id for name in JOINTS]
        self.q = self.model.jnt_qposadr[joint_ids]
        self.v = self.model.jnt_dofadr[joint_ids]
        self.actuators = np.array([self.model.actuator(name).id for name in JOINTS])
        self.limits = self.model.actuator_ctrlrange[self.actuators]
        self.base = self.model.body("base_link").id
        self.dock_body = self.model.body("charging_dock").id
        self.dock_pose = None
        self.dock_geom = self.model.geom("dock_contact").id
        self.body_ids = {self.model.body(i).name: i for i in range(1, self.model.nbody) if i != self.dock_body}
        self.wheels = [self.body_ids[f"{leg}_wheel"] for leg in LEGS]
        self.floor_geom = self.model.geom("floor").id
        self.reset(0., 0., 0.)
        wheel_centers = self.data.xpos[self.wheels] - self.data.xpos[self.base]
        self.support_xy = wheel_centers[:, :2]
        self.turn_joint_offsets = np.zeros(12)
        self.support_height_joints = np.zeros((4, 3))
        for index, (wheel, (x, y, _)) in enumerate(zip(self.wheels, wheel_centers)):
            leg = slice(3 * index, 3 * index + 3)
            jacobian = np.zeros((3, self.model.nv))
            self.mj.mj_jacBody(self.model, self.data, jacobian, None, wheel)
            # Bias the contact locations opposite the body's turn, and flex
            # the inside legs slightly while the outside legs carry the turn.
            wheel_offset = [.13 * y, -.13 * x, math.copysign(.009, y)]
            joint_matrix = jacobian[:, self.v[leg]]
            self.turn_joint_offsets[leg] = np.linalg.solve(joint_matrix, wheel_offset)
            self.support_height_joints[index] = np.linalg.solve(joint_matrix, [0., 0., 1.])

    def reset(self, x, y, yaw):
        self.mj.mj_resetData(self.model, self.data)
        self.data.qpos[:7] = [x, y, .568, math.cos(yaw / 2), 0., 0., math.sin(yaw / 2)]
        self.data.qpos[self.q] = NEUTRAL
        self.action = np.zeros(16, dtype=np.float32)
        self.target = NEUTRAL.copy()
        self.stance_angle = 0.
        self.rolling_yaw = 0.
        self.rolling_speed = 0.
        self.forward_feedback = 0.
        self.leg_turn = 0.
        self.pivot_time = 0.
        self.support_height = np.zeros(4)
        self.balance_stopped = False
        self.seat_fraction = 0.
        self.control_tick = 0
        self.remaining = 0.
        if self.dock_pose is not None:
            self.place_dock(*self.dock_pose)
        self.mj.mj_forward(self.model, self.data)

    def place_dock(self, x, y, yaw):
        self.dock_pose = (x, y, yaw)
        mocap = self.model.body_mocapid[self.dock_body]
        self.data.mocap_pos[mocap] = [x + DOCK_BODY_OFFSET * math.cos(yaw),
                                      y + DOCK_BODY_OFFSET * math.sin(yaw), 0.]
        self.data.mocap_quat[mocap] = [math.cos(yaw / 2), 0., 0., math.sin(yaw / 2)]

    def dock_contact(self):
        force = np.zeros(6)
        load = 0.
        for index, contact in enumerate(self.data.contact):
            if self.dock_geom in contact.geom and contact.efc_address >= 0:
                self.mj.mj_contactForce(self.model, self.data, index, force)
                load += force[0]
        return bool(load > 10.)

    def state(self):
        x, y = self.data.qpos[:2]
        rotation = self.data.xmat[self.base].reshape(3, 3)
        yaw = math.atan2(rotation[1, 0], rotation[0, 0])
        velocity = self.data.qvel[:3] @ rotation[:, 0]
        yaw_rate = rotation[2, :] @ self.data.qvel[3:6]
        return float(x), float(y), yaw, float(velocity), float(yaw_rate)

    def advance(self, dt, linear, angular, *, mode="rolling", narrow=False, compact=False,
                seated=False, turn_assist=False, precision_pivot=False, balance_control=True):
        if self.balance_stopped:
            return
        self.model.opt.solver = (
            self.mj.mjtSolver.mjSOL_PGS if mode == "rolling" and balance_control else self.default_solver
        )
        if mode == "rolling":
            if not narrow and abs(angular) > .32:
                # Tighten the turn without demanding wheel speeds that break contact.
                linear *= max(.5, .32 / abs(angular))
            limit = (.16 if abs(linear) > .03 else .4) if narrow else .32
            if turn_assist and abs(linear) <= .03:
                limit = .42 if precision_pivot and not narrow else min(limit, .23)
            angular = float(np.clip(angular, -limit, limit))
            if turn_assist:
                turn_fraction = float(np.clip((abs(angular) - .08) / .24, 0., 1.))
                speed_limit = 1. - .72 * turn_fraction
                tilt = math.acos(float(np.clip(self.data.xmat[self.base, 8], -1., 1.)))
                if tilt > math.radians(10.):
                    speed_limit = min(speed_limit, .27)
                    angular *= .70
                linear = math.copysign(min(abs(linear), speed_limit), linear)
            if balance_control and linear and linear * self.rolling_speed >= 0.:
                # Blend consecutive speed commands without delaying a stop or crossing
                # directly from forward drive torque into reverse.
                delta = (linear - self.rolling_speed) * -math.expm1(-dt / .14)
                change = .85 * dt
                self.rolling_speed += float(np.clip(delta, -change, change))
                linear = self.rolling_speed
            else:
                if balance_control:
                    linear = 0.
                self.rolling_speed = 0.
        else:
            self.rolling_speed = 0.
        if mode == "rolling" and not narrow and abs(linear) > .03:
            # Suppress small alternating corrections while rolling out of a bend.
            target_yaw = angular if abs(angular) >= .035 else 0.
            max_change = .65 * dt
            self.rolling_yaw += float(np.clip(target_yaw - self.rolling_yaw, -max_change, max_change))
            angular = self.rolling_yaw
        else:
            self.rolling_yaw = 0.
        rolling_fast = float(np.clip((abs(linear) - .25) / .45, 0., 1.))
        if turn_assist and mode == "rolling":
            turn = math.copysign(float(np.clip((abs(angular) - .07) / .23, 0., 1.)), angular)
            # At road speed, steer with the wheels and keep the stance level.
            turn *= 1. - rolling_fast
            if precision_pivot:
                turn *= .15
            self.leg_turn += float(np.clip(turn - self.leg_turn, -3. * dt, 3. * dt))
        else:
            self.leg_turn = 0.
        previous_pose = self.data.qpos.copy()
        self.remaining += dt
        while self.remaining >= self.model.opt.timestep:
            stepping_pivot = precision_pivot and mode == "rolling" and abs(angular) > .08 and abs(linear) < .03
            self.pivot_time = self.pivot_time + self.model.opt.timestep if stepping_pivot else 0.
            self.seat_fraction += float(np.clip(float(seated) - self.seat_fraction, -.0025, .0025))
            standing = abs(linear) < .005 and abs(angular) < .005
            if mode == "adaptive" and self.control_tick % 4 == 0:
                position = self.data.qpos[self.q] - NEUTRAL
                position[12:] = 0.
                rotation = self.data.xmat[self.base].reshape(3, 3)
                obs = np.r_[self.data.qvel[3:6] * .25, -rotation[2, :],
                            [np.clip(linear * 1.3, -.7, .7), 0., np.clip(angular * .65, -.5, .5)],
                            position, self.data.qvel[self.v] * .05, self.action]
                self.action = self.policy.run(None, {"obs": obs.astype(np.float32)[None, :]})[0][0]
                self.target = NEUTRAL + self.action * ACTION_SCALE
            torque = np.empty(16)
            leg_target = NEUTRAL[:12].copy()
            # Preserve a compact wheel stance as acceleration loads the suspension.
            stance_target = .035 + .015 * rolling_fast if compact and mode == "rolling" else 0.
            self.stance_angle += float(np.clip(stance_target - self.stance_angle, -.001, .001))
            leg_target[::3] = self.stance_angle * np.array([1., -1., 1., -1.])
            if self.seat_fraction:
                leg_target += self.seat_fraction * (SEATED_LEGS - leg_target)
            elif mode == "adaptive" and not standing:
                leg_target = self.target[:12]
            elif not standing:
                # Shift suspension compression slightly across the turn without commanding a step.
                lean = float(np.clip(linear * angular * .10, -.025, .025))
                lean *= 1. - rolling_fast
                if not narrow and abs(linear) > .03:
                    twist = .08 * angular * (1. - rolling_fast)
                    leg_target[::3] += [twist, twist, -twist, -twist]
                leg_target[[1, 4, 7, 10]] += [-lean, lean, lean, -lean]
                leg_target[[2, 5, 8, 11]] += [2*lean, -2*lean, -2*lean, 2*lean]
            if not self.seat_fraction and self.leg_turn:
                leg_target += self.leg_turn * self.turn_joint_offsets
            if stepping_pivot and not self.seat_fraction:
                # Unload one wheel at a time, keeping three supports on the ground.
                phase = self.pivot_time / .34
                leg = (0, 3, 1, 2)[int(phase) % 4]
                lift = .022 * math.sin(math.pi * (phase % 1.)) ** 2
                leg_target[3 * leg:3 * leg + 3] += lift * self.support_height_joints[leg]
            if balance_control and mode == "rolling" and not seated and not self.seat_fraction:
                up = self.data.xmat[self.base, 6:8]
                roll_rate, pitch_rate = self.data.qvel[3:5]
                tilt = .20 * up + np.array([
                    -(.055 + .030 * rolling_fast) * pitch_rate,
                    (.035 + .025 * rolling_fast) * roll_rate,
                ])
                # Flex the high side and extend the low side against the ground.
                target_height = np.clip(self.support_xy @ tilt, -.012, .012)
                change = .10 * self.model.opt.timestep
                self.support_height += np.clip(target_height - self.support_height, -change, change)
                leg_target += (self.support_height_joints * self.support_height[:, None]).ravel()
            else:
                self.support_height.fill(0.)
            torque[:12] = 80. * (leg_target - self.data.qpos[self.q[:12]]) - 2. * self.data.qvel[self.v[:12]]
            if standing:
                self.forward_feedback = 0.
                torque[12:] = -1.5 * self.data.qvel[self.v[12:]]
            else:
                _, _, _, forward, yaw_rate = self.state()
                if mode == "rolling" and balance_control and abs(linear) > .03:
                    gain = -math.expm1(-self.model.opt.timestep / .06)
                    self.forward_feedback += gain * (forward - self.forward_feedback)
                    forward = self.forward_feedback
                else:
                    self.forward_feedback = forward
                rotation = self.data.xmat[self.base].reshape(3, 3)
                wheels_y = (self.data.xpos[self.wheels] - self.data.xpos[self.base]) @ rotation[:, 1]
                travel = linear + .6 * (linear - forward)
                turning = angular + (2.2 if mode == "rolling" else .9) * (angular - yaw_rate)
                wheel_rates = -(travel - turning * wheels_y) / .09
                if mode == "adaptive":
                    wheel_rates = .75 * wheel_rates + .25 * self.target[12:]
                torque[12:] = 1.35 * (wheel_rates - self.data.qvel[self.v[12:]])
            self.data.ctrl[self.actuators] = np.clip(torque, self.limits[:, 0], self.limits[:, 1])
            if mode == "rolling":
                self.rolling_step()
            else:
                self.mj.mj_step(self.model, self.data)
            if not seated and self.seat_fraction <= .001:
                pose = self.data.qpos
                up_z = 1. - 2. * (pose[4] ** 2 + pose[5] ** 2)
                if not np.isfinite(pose).all() or pose[2] < .35 or up_z < math.cos(math.radians(31.)):
                    self.balance_stopped = True
                    self.remaining = 0.
                    self.reject_step(previous_pose)
                    return
            self.control_tick += 1
            self.remaining -= self.model.opt.timestep
        self.mj.mj_forward(self.model, self.data)

    def rolling_step(self):
        self.mj.mj_step1(self.model, self.data)
        for index in range(self.data.ncon):
            contact = self.data.contact[index]
            first, second = (int(geom) for geom in contact.geom)
            if self.floor_geom not in (first, second):
                continue
            tyre = self.model.geom_bodyid[second if first == self.floor_geom else first]
            if tyre not in self.wheels:
                continue
            frame = contact.frame.reshape(3, 3)
            normal = frame[0]
            axle = self.data.xmat[tyre].reshape(3, 3)[:, 1]
            lateral = axle - normal * (axle @ normal)
            length = np.linalg.norm(lateral)
            if length > 1e-6:
                frame[1] = lateral / length
                frame[2] = np.cross(normal, frame[1])
                contact.friction[:2] = (.045, 1.)
        self.mj.mj_makeConstraint(self.model, self.data)
        # Rebuilding contacts invalidates the constraint islands in the arena.
        # MuJoCo 3.12 also uses those islands for PGS.
        self.mj.mj_island(self.model, self.data)
        self.mj.mj_projectConstraint(self.model, self.data)
        self.mj.mj_fwdVelocity(self.model, self.data)
        self.mj.mj_step2(self.model, self.data)

    def reject_step(self, previous):
        self.rolling_speed = 0.
        self.forward_feedback = 0.
        self.data.qpos[:] = previous
        self.data.qvel.fill(0.)
        self.data.qacc_warmstart.fill(0.)
        self.data.ctrl.fill(0.)
        self.mj.mj_forward(self.model, self.data)

    def body_transforms(self):
        x, y, heading, _, _ = self.state()
        c, s = math.cos(heading), math.sin(heading)
        rotation = np.array([[c, s, 0.], [-s, c, 0.], [0., 0., 1.]])
        origin = np.array([x, y, 0.])
        for name, i in self.body_ids.items():
            relative = rotation @ self.data.xmat[i].reshape(3, 3)
            position = rotation @ (self.data.xpos[i] - origin)
            quaternion = np.zeros(4)
            self.mj.mju_mat2Quat(quaternion, relative.ravel())
            yield name, position, quaternion

    def joint_state(self):
        return [self.data.qpos[self.q].tolist(), self.data.qvel[self.v].tolist(),
                self.data.actuator_force[self.actuators].tolist()]

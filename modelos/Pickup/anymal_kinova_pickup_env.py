from __future__ import annotations

import torch
import math
import os

from collections import deque

import isaaclab.utils.math as tf
import isaaclab.sim as sim_utils

from isaaclab.assets import Articulation, RigidObject
from isaaclab.envs import DirectRLEnv
from isaaclab.sensors import ContactSensor

from .anymal_kinova_pickup_env_cfg import AnymalKinovaPickupEnvCfg
from .joint_mapping import (
    get_leg_joint_indices,
    get_arm_joint_indices,
    get_gripper_joint_indices,
)


class TrainingLogger:

    def __init__(
        self,
        num_envs: int,
        log_interval: int = 500,
        device: str = "cuda:0",
    ):

        self.num_envs = num_envs
        self.log_interval = log_interval
        self.device = device

        self.recent_rewards = deque(maxlen=1000)
        self.recent_pickups = deque(maxlen=1000)
        self.recent_max_phases = deque(maxlen=1000)

        self.current_episode_rewards = torch.zeros(
            num_envs,
            device=device,
        )

        self.total_episodes = 0
        self.total_steps = 0


    def log_step(
        self,
        rewards: torch.Tensor,
        dones: torch.Tensor,
        pickups: torch.Tensor,
        phases: torch.Tensor = None,
    ):

        self.current_episode_rewards += rewards

        self.total_steps += self.num_envs

        if dones.any():

            finished_envs = dones.nonzero(as_tuple=True)[0]

            for env_idx in finished_envs:

                self.recent_rewards.append(
                    self.current_episode_rewards[env_idx].item()
                )

                self.recent_pickups.append(
                    pickups[env_idx].item()
                )

                if phases is not None:

                    self.recent_max_phases.append(
                        phases[env_idx].item()
                    )

                self.total_episodes += 1

            self.current_episode_rewards[finished_envs] = 0.0

            if (
                self.total_episodes > 0
                and self.total_episodes % self.log_interval == 0
            ):

                self._print_stats()


    def _print_stats(self):

        if not self.recent_rewards:
            return

        print(
            f"\n{'='*100}"
        )

        print(
            f"📊 EPISODIO {self.total_episodes:,} | PASOS {self.total_steps:,}"
        )

        print(
            f"{'='*100}"
        )

        print(
            f"Reward medio: "
            f"{sum(self.recent_rewards)/len(self.recent_rewards):>10.1f} "
            f"(max: {max(self.recent_rewards):.1f}, "
            f"min: {min(self.recent_rewards):.1f})"
        )

        print(
            f"Success rate: "
            f"{sum(self.recent_pickups)/len(self.recent_pickups)*100:>9.1f}% "
            f"({sum(self.recent_pickups)}/{len(self.recent_pickups)})"
        )

        if self.recent_max_phases:

            phases = list(
                self.recent_max_phases
            )

            print(
                f"\nFases alcanzadas:"
            )

            print(
                f"  Fase 0/1: "
                f"{(phases.count(0) + phases.count(1))/len(phases)*100:>5.1f}%"
            )

            print(
                f"  Fase 2:   "
                f"{phases.count(2)/len(phases)*100:>5.1f}%"
            )

            print(
                f"  Fase 3:   "
                f"{phases.count(3)/len(phases)*100:>5.1f}%"
            )

        print(
            f"{'='*100}\n"
        )


class AnymalKinovaPickupEnv(DirectRLEnv):

    cfg: AnymalKinovaPickupEnvCfg


    def __init__(
        self,
        cfg: AnymalKinovaPickupEnvCfg,
        render_mode: str | None = None,
        **kwargs,
    ):

        super().__init__(
            cfg=cfg,
            render_mode=render_mode,
            **kwargs,
        )

        self._actions = torch.zeros(
            self.num_envs,
            7,
            device=self.device,
        )

        self._previous_actions = torch.zeros(
            self.num_envs,
            7,
            device=self.device,
        )

        self._time_in_current_phase = torch.zeros(
            self.num_envs,
            dtype=torch.int32,
            device=self.device,
        )

        self._task_phase = torch.zeros(
            self.num_envs,
            dtype=torch.long,
            device=self.device,
        )

        self._max_phase_reached = torch.zeros(
            self.num_envs,
            dtype=torch.long,
            device=self.device,
        )

        self._pickup_success = torch.zeros(
            self.num_envs,
            dtype=torch.bool,
            device=self.device,
        )

        self._is_holding = torch.zeros(
            self.num_envs,
            dtype=torch.bool,
            device=self.device,
        )

        self._contact_frames = torch.zeros(
            self.num_envs,
            dtype=torch.int32,
            device=self.device,
        )

        self._leg_joint_indices = get_leg_joint_indices(
            self._robot,
            self.device,
        )

        self._arm_joint_indices = get_arm_joint_indices(
            self._robot,
            self.device,
        )

        self._gripper_joint_indices = get_gripper_joint_indices(
            self._robot,
            self.device,
        )

        body_names = self._robot.body_names

        self._end_effector_body_id = None

        for i, name in enumerate(body_names):

            if "j2n6s300_link_6" in name.lower():

                self._end_effector_body_id = i

                break

        if self._end_effector_body_id is None:

            raise ValueError(
                "No se encontró j2n6s300_link_6 en los body names del robot."
            )

        self.logger = TrainingLogger(
            num_envs=self.num_envs,
            log_interval=500,
            device=self.device,
        )


    def _update_thresholds_curriculum(self):

        if self.logger.total_episodes < 1000:
            return

        if len(self.logger.recent_pickups) < 100:
            return

        success_rate = (
            sum(list(self.logger.recent_pickups)[-1000:])
            / min(
                1000,
                len(self.logger.recent_pickups),
            )
        )

        if success_rate > 0.05:

            self.cfg.phase1_xy_threshold = max(
                0.10,
                self.cfg.phase1_xy_threshold * 0.95,
            )

            self.cfg.phase1_orient_threshold = min(
                0.85,
                self.cfg.phase1_orient_threshold + 0.01,
            )

            self.cfg.phase1_z_threshold = max(
                0.12,
                self.cfg.phase1_z_threshold * 0.95,
            )

            self.cfg.min_height_above_box = min(
                -0.02,
                self.cfg.min_height_above_box + 0.01,
            )


    def _setup_scene(self):

        self._robot = Articulation(
            self.cfg.robot
        )

        self.scene.articulations["robot"] = self._robot

        self._caja = RigidObject(
            self.cfg.caja
        )

        self.scene.rigid_objects["caja"] = self._caja

        self._contact_sensor = ContactSensor(
            self.cfg.contact_sensor
        )

        self.scene.sensors["contact_sensor"] = self._contact_sensor

        self.cfg.terrain.num_envs = self.scene.cfg.num_envs

        self.cfg.terrain.env_spacing = self.scene.cfg.env_spacing

        self._terrain = self.cfg.terrain.class_type(
            self.cfg.terrain
        )

        self.scene.clone_environments(
            copy_from_source=False
        )

        if self.device == "cpu":

            self.scene.filter_collisions(
                global_prim_paths=[
                    self.cfg.terrain.prim_path
                ]
            )

        light_cfg = sim_utils.DomeLightCfg(
            intensity=2000.0,
            color=(0.75, 0.75, 0.75),
        )

        light_cfg.func(
            "/World/Light",
            light_cfg,
        )

        self._base_id = None


    def _pre_physics_step(
        self,
        actions: torch.Tensor,
    ):

        self._actions = torch.clamp(
            actions.clone(),
            -1.0,
            1.0,
        )

        self._processed_actions = (
            self._robot.data.default_joint_pos.clone()
        )

        arm_commands = self._actions[
            :,
            0:6,
        ]

        self._processed_actions[
            :,
            self._arm_joint_indices,
        ] = (
            self._robot.data.default_joint_pos[
                :,
                self._arm_joint_indices,
            ]
            + arm_commands * 6.28318
        )

        gripper_cmd = self._actions[
            :,
            6,
        ]

        gripper_target = (
            (gripper_cmd + 1.0)
            / 2.0
            * 1.2
        )

        self._processed_actions[
            :,
            self._gripper_joint_indices,
        ] = gripper_target.unsqueeze(
            1
        ).expand(
            -1,
            len(self._gripper_joint_indices),
        )


    def _apply_action(self):

        self._robot.set_joint_position_target(
            self._processed_actions
        )


    def _get_observations(self) -> dict:

        self._previous_actions = self._actions.clone()

        robot_pos = (
            self._robot.data.root_pos_w[
                :,
                :2,
            ]
        )

        box_pos = (
            self._caja.data.root_pos_w[
                :,
                :2,
            ]
        )

        box_height = (
            self._caja.data.root_pos_w[
                :,
                2,
            ]
        )

        rel_box = box_pos - robot_pos

        distance = torch.norm(
            rel_box,
            dim=1,
            keepdim=True,
        )

        rel_box_normalized = (
            rel_box
            / torch.clamp(
                distance,
                min=0.1,
            )
        )

        robot_yaw = (
            self._robot.data.heading_w.squeeze(-1)
            if self._robot.data.heading_w.dim() > 1
            else self._robot.data.heading_w
        )

        angle_to_box = (
            torch.atan2(
                rel_box[:, 1],
                rel_box[:, 0],
            )
            - robot_yaw
        )

        angle_to_box = torch.atan2(
            torch.sin(angle_to_box),
            torch.cos(angle_to_box),
        )

        arm_pos = (
            self._robot.data.joint_pos[
                :,
                self._arm_joint_indices,
            ]
        )

        arm_pos_normalized = (
            arm_pos
            - self._robot.data.default_joint_pos[
                :,
                self._arm_joint_indices,
            ]
        ) / 3.14

        ee_pos_world = (
            self._robot.data.body_pos_w[
                :,
                self._end_effector_body_id,
                :,
            ]
        )

        ee_quat_world = (
            self._robot.data.body_quat_w[
                :,
                self._end_effector_body_id,
                :,
            ]
        )

        robot_pos_3d = (
            self._robot.data.root_pos_w
        )

        box_pos_3d = (
            self._caja.data.root_pos_w
        )

        ee_rel_world = (
            ee_pos_world - robot_pos_3d
        )

        box_rel_world = (
            box_pos_3d - robot_pos_3d
        )

        cos_yaw = torch.cos(
            robot_yaw
        )

        sin_yaw = torch.sin(
            robot_yaw
        )

        ee_rel_x = (
            ee_rel_world[:, 0] * cos_yaw
            + ee_rel_world[:, 1] * sin_yaw
        )

        ee_rel_y = (
            -ee_rel_world[:, 0] * sin_yaw
            + ee_rel_world[:, 1] * cos_yaw
        )

        ee_rel_z = (
            ee_rel_world[:, 2]
        )

        box_rel_x = (
            box_rel_world[:, 0] * cos_yaw
            + box_rel_world[:, 1] * sin_yaw
        )

        box_rel_y = (
            -box_rel_world[:, 0] * sin_yaw
            + box_rel_world[:, 1] * cos_yaw
        )

        box_rel_z = (
            box_rel_world[:, 2]
        )

        ee_pos_relative = torch.stack(
            [
                ee_rel_x,
                ee_rel_y,
                ee_rel_z,
            ],
            dim=1,
        )

        box_pos_relative = torch.stack(
            [
                box_rel_x,
                box_rel_y,
                box_rel_z,
            ],
            dim=1,
        )

        ee_to_box_relative = (
            box_pos_relative
            - ee_pos_relative
        )

        robot_quat = torch.stack(
            [
                torch.cos(robot_yaw / 2),
                torch.zeros_like(robot_yaw),
                torch.zeros_like(robot_yaw),
                torch.sin(robot_yaw / 2),
            ],
            dim=1,
        )

        ee_quat_relative = tf.quat_mul(
            tf.quat_conjugate(robot_quat),
            ee_quat_world,
        )

        ee_rot_vec = tf.axis_angle_from_quat(
            ee_quat_relative
        )

        phase_one_hot = torch.zeros(
            self.num_envs,
            4,
            device=self.device,
        )

        phase_one_hot[
            torch.arange(self.num_envs),
            self._task_phase,
        ] = 1.0

        time_in_phase_normalized = (
            self.episode_length_buf.float()
            / self.max_episode_length
        ).unsqueeze(-1)

        obs = torch.cat(
            [
                rel_box_normalized,
                (box_height - 0.05).unsqueeze(-1),
                distance,
                angle_to_box.unsqueeze(-1),
                robot_yaw.unsqueeze(-1),
                torch.cos(robot_yaw).unsqueeze(-1),
                torch.sin(robot_yaw).unsqueeze(-1),
                arm_pos_normalized,
                ee_pos_relative,
                ee_to_box_relative,
                ee_rot_vec,
                phase_one_hot,
                time_in_phase_normalized,
            ],
            dim=-1,
        )

        return {
            "policy": obs
        }


    def _get_rewards(self) -> torch.Tensor:

        prev_max_phase = (
            self._max_phase_reached.clone()
        )

        prev_task_phase = (
            self._task_phase.clone()
        )

        robot_pos_2d = (
            self._robot.data.root_pos_w[
                :,
                :2,
            ]
        )

        box_pos_3d = (
            self._caja.data.root_pos_w
        )

        box_height = (
            box_pos_3d[:, 2]
        )

        ee_pos = (
            self._robot.data.body_pos_w[
                :,
                self._end_effector_body_id,
                :,
            ]
        )

        ee_quat = (
            self._robot.data.body_quat_w[
                :,
                self._end_effector_body_id,
                :,
            ]
        )

        palm_offset = torch.tensor(
            [0.0, 0.0, -0.10],
            device=self.device,
        ).repeat(
            self.num_envs,
            1,
        )

        palm_pos = (
            ee_pos
            + tf.quat_apply(
                ee_quat,
                palm_offset,
            )
        )

        robot_to_box_dist = torch.norm(
            robot_pos_2d
            - box_pos_3d[:, :2],
            dim=1,
        )

        box_top = (
            box_height + 0.05
        )

        height_above_box = (
            palm_pos[:, 2]
            - box_top
        )

        is_above_box = (
            height_above_box
            > self.cfg.min_height_above_box
        )

        palm_normal = tf.quat_apply(
            ee_quat,
            torch.tensor(
                [0.0, 0.0, -1.0],
                device=self.device,
            ).repeat(
                self.num_envs,
                1,
            ),
        )

        world_down = torch.tensor(
            [0.0, 0.0, -1.0],
            device=self.device,
        ).repeat(
            self.num_envs,
            1,
        )

        orientation_alignment = torch.clamp(
            torch.sum(
                palm_normal * world_down,
                dim=1,
            ),
            0.0,
            1.0,
        )

        gripper_pos = (
            self._robot.data.joint_pos[
                :,
                self._gripper_joint_indices,
            ]
        )

        gripper_state = (
            gripper_pos.mean(
                dim=1
            )
        )

        is_gripper_closed = (
            gripper_state > 0.25
        )

        gripper_progress = torch.clamp(
            gripper_state / 1.2,
            0.0,
            1.0,
        )

        target_grasp_point = (
            box_pos_3d.clone()
        )

        target_grasp_point[
            :,
            2,
        ] = box_top

        palm_to_target_dist_xy = torch.norm(
            palm_pos[:, :2]
            - target_grasp_point[:, :2],
            dim=1,
        )

        palm_to_target_dist_z = torch.abs(
            palm_pos[:, 2]
            - target_grasp_point[:, 2]
        )

        is_well_positioned = (
            (palm_to_target_dist_xy < 0.05)
            & (palm_to_target_dist_z < 0.08)
        )

        is_at_contact_point = (
            is_well_positioned
            & is_gripper_closed
        )

        self._contact_frames = torch.where(
            is_at_contact_point,
            self._contact_frames + 1,
            torch.zeros_like(
                self._contact_frames
            ),
        )

        self._is_holding = (
            self._contact_frames >= 10
        )

        phase_1_complete = (
            (orientation_alignment > 0.85)
            & (
                (palm_to_target_dist_xy < self.cfg.phase1_xy_threshold)
                | self._is_holding
            )
            & is_above_box
        )

        phase_2_complete = (
            self._is_holding
            & phase_1_complete
        )

        self._task_phase = torch.ones_like(
            self._task_phase
        )

        self._task_phase = torch.where(
            phase_1_complete,
            torch.tensor(
                2,
                device=self.device,
            ),
            self._task_phase,
        )

        self._task_phase = torch.where(
            phase_2_complete,
            torch.tensor(
                3,
                device=self.device,
            ),
            self._task_phase,
        )

        self._max_phase_reached = torch.maximum(
            self._max_phase_reached,
            self._task_phase,
        )

        self._time_in_current_phase = torch.where(
            self._task_phase == prev_task_phase,
            self._time_in_current_phase + 1,
            torch.zeros_like(
                self._time_in_current_phase
            ),
        )

        in_phase_1 = (
            self._task_phase == 1
        )

        in_phase_2 = (
            self._task_phase == 2
        )

        in_phase_3 = (
            self._task_phase == 3
        )

        arm_engaged = torch.clamp(
            1.0
            - palm_to_target_dist_xy / 0.5,
            0.0,
            1.0,
        )

        xy_attenuation = torch.clamp(
            1.0
            - (
                palm_to_target_dist_xy
                / 0.30
            ),
            0.0,
            1.0,
        )

        z_descent_reward = (
            xy_attenuation
            * torch.exp(
                -4.0 * palm_to_target_dist_z
            )
            * 12000.0
        )

        z_threshold_bonus = (
            (
                palm_to_target_dist_z < 0.15
            ).float()
            * 1000.0

            + (
                palm_to_target_dist_z < 0.10
            ).float()
            * 2000.0

            + (
                (palm_to_target_dist_z < 0.08)
                & (palm_to_target_dist_xy < 0.05)
            ).float()
            * 4000.0

            + (
                (palm_to_target_dist_z < 0.05)
                & (palm_to_target_dist_xy < 0.05)
            ).float()
            * 8000.0
        ) * xy_attenuation

        xy_tracking_reward = (
            arm_engaged
            * torch.exp(
                -5.0 * palm_to_target_dist_xy
            )
            * 5000.0
        )

        orient_reward = (
            (orientation_alignment ** 3)
            * arm_engaged
            * self.cfg.orientation_reward_scale
        )

        hand_open_reward = (
            (~is_well_positioned).float()
            * (1.0 - gripper_progress)
            * 8000.0
        )

        hand_close_reward = (
            is_well_positioned.float()
            * (~self._is_holding).float()
            * gripper_progress
            * 15000.0
        )

        contact_bonus = (
            (in_phase_2 | in_phase_3).float()
            * self._is_holding.float()
            * 20000.0
        )

        grasp_reward = (
            hand_open_reward
            + hand_close_reward
            + contact_bonus
        )

        is_lifting = (
            box_height > 0.06
        )

        lifting_contact_bonus = (
            is_lifting.float()
            * self._is_holding.float()
            * 3000.0
            * self.step_dt
        )

        lift_progress = torch.clamp(
            (box_height - 0.05)
            / 0.45,
            0.0,
            1.0,
        )

        lift_reward = (
            lift_progress
            * self.cfg.lift_reward_scale
            * self._is_holding.float()
        )

        box_lifted = (
            box_height
            > self.cfg.grasp_height_threshold
        )

        success = (
            box_lifted
            & self._is_holding
            & in_phase_3
        )

        success_bonus = (
            success.float()
            * self.cfg.success_bonus
        )

        self._pickup_success |= success

        reward_components = torch.zeros(
            self.num_envs,
            device=self.device,
        )

        alignment_rewards = (
            xy_tracking_reward
            + z_descent_reward
            + z_threshold_bonus
            + orient_reward
        )

        reward_components += (
            in_phase_1.float()
            * alignment_rewards
        )

        reward_components += (
            in_phase_2.float()
            * (
                alignment_rewards
                + grasp_reward
            )
        )

        reward_components += (
            in_phase_3.float()
            * (
                alignment_rewards
                + grasp_reward
                + lift_reward
            )
        )

        phase_bonus = torch.zeros(
            self.num_envs,
            device=self.device,
        )

        new_max_phase_achieved = (
            self._max_phase_reached
            > prev_max_phase
        )

        phase_bonus += (
            new_max_phase_achieved.float()
            * (
                self._max_phase_reached == 2
            ).float()
            * self.cfg.phase_2_bonus
        )

        phase_bonus += (
            new_max_phase_achieved.float()
            * (
                self._max_phase_reached == 3
            ).float()
            * self.cfg.phase_3_bonus
        )

        is_stagnant_in_phase_3 = (
            in_phase_3
            & (~is_lifting)
        )

        stagnation_penalty = (
            (
                in_phase_2.float()
                + is_stagnant_in_phase_3.float()
            )
            * self._time_in_current_phase.float()
            * -5.0
            * self.step_dt
        )

        action_rate_penalty = (
            torch.sum(
                torch.square(
                    self._actions
                    - self._previous_actions
                ),
                dim=1,
            )
            * self.cfg.action_rate_penalty_scale
        )

        box_dropped = (
            (box_height < 0.1)
            & self._pickup_success
        )

        drop_penalty = (
            box_dropped.float()
            * self.cfg.drop_penalty
        )

        time_penalty = (
            self.cfg.time_penalty_scale
            * self.step_dt
        )

        reward = (
            reward_components
            * self.step_dt
            + success_bonus
            + phase_bonus
            + lifting_contact_bonus
            + stagnation_penalty
            + action_rate_penalty
            + drop_penalty
            + time_penalty
        )

        self.logger.log_step(
            reward,
            self.reset_buf > 0,
            self._pickup_success,
            self._max_phase_reached,
        )

        return reward


    def _get_dones(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor]:

        time_out = (
            self.episode_length_buf
            >= self.max_episode_length - 1
        )

        box_height = (
            self._caja.data.root_pos_w[
                :,
                2,
            ]
        )

        box_lifted = (
            box_height
            > self.cfg.grasp_height_threshold
        )

        in_phase_3 = (
            self._task_phase == 3
        )

        success = (
            box_lifted
            & self._is_holding
            & in_phase_3
        )

        died = torch.zeros_like(
            time_out
        )

        return (
            died | success,
            time_out,
        )


    def _update_curriculum(
        self,
        episode_count: int,
    ):

        pass


    def _reset_idx(
        self,
        env_ids: torch.Tensor | None,
    ):

        if (
            env_ids is None
            or len(env_ids) == self.num_envs
        ):

            self._update_thresholds_curriculum()

            env_ids = self._robot._ALL_INDICES

        self._robot.reset(
            env_ids
        )

        self._caja.reset(
            env_ids
        )

        super()._reset_idx(
            env_ids
        )

        if len(env_ids) == self.num_envs:

            self.episode_length_buf[:] = torch.randint_like(
                self.episode_length_buf,
                high=int(
                    self.max_episode_length
                ),
            )

        self._actions[
            env_ids
        ] = 0.0

        self._previous_actions[
            env_ids
        ] = 0.0

        self._time_in_current_phase[
            env_ids
        ] = 0

        self._pickup_success[
            env_ids
        ] = False

        self._task_phase[
            env_ids
        ] = 1

        self._max_phase_reached[
            env_ids
        ] = 1

        self._is_holding[
            env_ids
        ] = False

        self._contact_frames[
            env_ids
        ] = 0

        env_origins = (
            self._terrain.env_origins[
                env_ids
            ]
        )

        robot_state = (
            self._robot.data.default_root_state[
                env_ids
            ].clone()
        )

        robot_state[
            :,
            :3
        ] += env_origins

        self._robot.write_root_pose_to_sim(
            robot_state[:, :7],
            env_ids,
        )

        self._robot.write_root_velocity_to_sim(
            robot_state[:, 7:],
            env_ids,
        )

        self._robot.write_joint_state_to_sim(
            self._robot.data.default_joint_pos[
                env_ids
            ],
            self._robot.data.default_joint_vel[
                env_ids
            ],
            None,
            env_ids,
        )

        n = len(
            env_ids
        )

        distancias = (
            torch.rand(
                n,
                device=self.device,
            )
            * 0.10
            + 0.45
        )

        angulos = (
            (math.pi / 2.0)
            + (
                torch.rand(
                    n,
                    device=self.device,
                )
                - 0.5
            )
            * (
                math.pi / 6.0
            )
        )

        box_offset_x = (
            distancias
            * torch.cos(
                angulos
            )
        )

        box_offset_y = (
            distancias
            * torch.sin(
                angulos
            )
        )

        caja_state = (
            self._caja.data.default_root_state[
                env_ids
            ].clone()
        )

        robot_pos_world = (
            robot_state[:, :2]
        )

        caja_state[
            :,
            0
        ] = (
            robot_pos_world[:, 0]
            + box_offset_x
        )

        caja_state[
            :,
            1
        ] = (
            robot_pos_world[:, 1]
            + box_offset_y
        )

        caja_state[
            :,
            2
        ] = (
            env_origins[:, 2]
            + 0.05
        )

        box_yaws = (
            torch.rand(
                n,
                device=self.device,
            )
            * 2
            * math.pi
        )

        caja_state[
            :,
            3
        ] = torch.cos(
            box_yaws / 2
        )

        caja_state[
            :,
            4
        ] = 0.0

        caja_state[
            :,
            5
        ] = 0.0

        caja_state[
            :,
            6
        ] = torch.sin(
            box_yaws / 2
        )

        caja_state[
            :,
            7:
        ] = 0.0

        self._caja.write_root_pose_to_sim(
            caja_state[:, :7],
            env_ids,
        )

        self._caja.write_root_velocity_to_sim(
            caja_state[:, 7:],
            env_ids,
        )
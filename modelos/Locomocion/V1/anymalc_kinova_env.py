from __future__ import annotations


import torch
import gymnasium as gym


import isaaclab.sim as sim_utils

from isaaclab.assets import Articulation
from isaaclab.envs import DirectRLEnv
from isaaclab.sensors import ContactSensor


from .anymalc_kinova_env_cfg import AnymalConBrazoEnvCfg
from .joint_mapping import (
    get_leg_joint_indices,
    get_arm_joint_indices,
)



class AnymalConBrazoEnv(DirectRLEnv):

    cfg: AnymalConBrazoEnvCfg


    def __init__(
        self,
        cfg: AnymalConBrazoEnvCfg,
        render_mode: str | None = None,
        **kwargs
    ):

        super().__init__(
            cfg,
            render_mode,
            **kwargs
        )


        self._actions = torch.zeros(
            self.num_envs,
            gym.spaces.flatdim(
                self.single_action_space
            ),
            device=self.device
        )


        self._previous_actions = torch.zeros_like(
            self._actions
        )


        self._commands = torch.zeros(
            self.num_envs,
            4,
            device=self.device
        )


        self._command_counter = torch.zeros(
            self.num_envs,
            dtype=torch.int32,
            device=self.device
        )


        self._step_count = 0

        self._episode_count = 0

        self._last_log_step = 0


        self._episode_sums = {
            key: torch.zeros(
                self.num_envs,
                dtype=torch.float,
                device=self.device
            )

            for key in [
                "lin_vel_tracking",
                "lin_vel_error",
                "ang_vel_tracking",
                "ang_vel_error",
                "standing_penalty",
                "standing_air_time_penalty",
                "z_vel_penalty",
                "ang_vel_xy_penalty",
                "joint_torque_penalty",
                "joint_accel_penalty",
                "action_rate_penalty",
                "feet_air_time",
                "undesired_contacts",
                "flat_orientation",
            ]
        }


        self._reward_accumulator = 0.0

        self._velocity_accumulator = 0.0

        self._height_accumulator = 0.0

        self._tracking_error_accumulator = 0.0


        self._base_id, _ = self._contact_sensor.find_bodies(
            "base"
        )


        self._undesired_contact_body_ids, _ = (
            self._contact_sensor.find_bodies(
                ".*THIGH"
            )
        )


        self._leg_joint_indices = get_leg_joint_indices(
            self._robot,
            self.device
        )


        self._arm_joint_indices = get_arm_joint_indices(
            self._robot,
            self.device
        )


        feet_body_names = self._contact_sensor.body_names


        def find_foot_index(
            foot_name
        ):

            for i, name in enumerate(
                feet_body_names
            ):

                if foot_name in name:

                    return i


            raise ValueError(
                f"No se encontró {foot_name}"
            )


        self._lf_foot_idx = find_foot_index(
            "LF_FOOT"
        )

        self._rf_foot_idx = find_foot_index(
            "RF_FOOT"
        )

        self._lh_foot_idx = find_foot_index(
            "LH_FOOT"
        )

        self._rh_foot_idx = find_foot_index(
            "RH_FOOT"
        )


    def _setup_scene(
        self
    ):

        self._robot = Articulation(
            self.cfg.robot
        )


        self.scene.articulations[
            "robot"
        ] = self._robot


        self._contact_sensor = ContactSensor(
            self.cfg.contact_sensor
        )


        self.scene.sensors[
            "contact_sensor"
        ] = self._contact_sensor


        self.cfg.terrain.num_envs = (
            self.scene.cfg.num_envs
        )


        self.cfg.terrain.env_spacing = (
            self.scene.cfg.env_spacing
        )


        self._terrain = (
            self.cfg.terrain.class_type(
                self.cfg.terrain
            )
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
            color=(
                0.75,
                0.75,
                0.75
            )
        )


        light_cfg.func(
            "/World/Light",
            light_cfg
        )


    def _pre_physics_step(
        self,
        actions: torch.Tensor
    ):

        self._actions = actions.clone()


        speed_scale = (
            self._commands[
                :,
                3
            ].unsqueeze(-1)
        )


        scaled_actions = (
            self._actions
            * speed_scale
        )


        self._processed_actions = (
            self._robot.data.default_joint_pos.clone()
        )


        self._processed_actions[
            :,
            self._leg_joint_indices
        ] += (
            self.cfg.action_scale
            * scaled_actions
        )


        self._command_counter += 1


        change_cmd_mask = (
            self._command_counter
            >= self.cfg.command_change_interval
        )


        if torch.any(
            change_cmd_mask
        ):

            self._resample_commands(
                change_cmd_mask
            )


            self._command_counter[
                change_cmd_mask
            ] = 0


        self._step_count += 1


    def _apply_action(
        self
    ):

        self._robot.set_joint_position_target(
            self._processed_actions
        )


    def _resample_commands(
        self,
        env_mask: torch.Tensor
    ):

        n_envs_change = (
            torch.sum(
                env_mask
            ).item()
        )


        if n_envs_change == 0:

            return


        env_ids = torch.where(
            env_mask
        )[0]


        rand = torch.rand(
            n_envs_change,
            device=self.device
        )


        standing_mask = (
            rand
            < self.cfg.standing_command_prob
        )


        low_speed_mask = (
            (rand >= self.cfg.standing_command_prob)
            &
            (
                rand
                < (
                    self.cfg.standing_command_prob
                    + self.cfg.low_speed_command_prob
                )
            )
        )


        high_speed_mask = (
            rand
            >= (
                self.cfg.standing_command_prob
                + self.cfg.low_speed_command_prob
            )
        )


        new_commands = torch.zeros(
            n_envs_change,
            4,
            device=self.device
        )


        if torch.any(
            low_speed_mask
        ):

            n_low = int(
                torch.sum(
                    low_speed_mask
                ).item()
            )


            new_commands[
                low_speed_mask,
                0
            ] = (
                torch.rand(
                    n_low,
                    device=self.device
                )
                * 0.3
                + 0.1
            )


            new_commands[
                low_speed_mask,
                1
            ] = (
                torch.rand(
                    n_low,
                    device=self.device
                )
                - 0.5
            ) * 0.3


            new_commands[
                low_speed_mask,
                2
            ] = (
                torch.rand(
                    n_low,
                    device=self.device
                )
                - 0.5
            ) * 1.0


            new_commands[
                low_speed_mask,
                3
            ] = (
                torch.rand(
                    n_low,
                    device=self.device
                )
                * 0.7
                + 0.3
            )


        if torch.any(
            high_speed_mask
        ):

            n_high = int(
                torch.sum(
                    high_speed_mask
                ).item()
            )


            new_commands[
                high_speed_mask,
                0
            ] = (
                torch.rand(
                    n_high,
                    device=self.device
                )
                * 0.6
                + 0.4
            )


            new_commands[
                high_speed_mask,
                1
            ] = (
                torch.rand(
                    n_high,
                    device=self.device
                )
                - 0.5
            ) * 0.6


            new_commands[
                high_speed_mask,
                2
            ] = (
                torch.rand(
                    n_high,
                    device=self.device
                )
                - 0.5
            ) * 2.0


            new_commands[
                high_speed_mask,
                3
            ] = (
                torch.rand(
                    n_high,
                    device=self.device
                )
                * 0.4
                + 0.6
            )


        self._commands[
            env_ids
        ] = new_commands


    def _get_observations(
        self
    ) -> dict:

        self._previous_actions = (
            self._actions.clone()
        )


        joint_pos = (
            self._robot.data.joint_pos[
                :,
                self._leg_joint_indices
            ]
        )


        joint_vel = (
            self._robot.data.joint_vel[
                :,
                self._leg_joint_indices
            ]
        )


        joint_pos_rel = (
            joint_pos
            - self._robot.data.default_joint_pos[
                :,
                self._leg_joint_indices
            ]
        )


        arm_joint_pos = (
            self._robot.data.joint_pos[
                :,
                self._arm_joint_indices
            ]
        )


        arm_joint_pos_rel = (
            arm_joint_pos
            - self._robot.data.default_joint_pos[
                :,
                self._arm_joint_indices
            ]
        )


        obs = torch.cat(
            [
                self._robot.data.root_lin_vel_b,
                self._robot.data.root_ang_vel_b,
                self._robot.data.projected_gravity_b,
                self._commands,
                joint_pos_rel,
                joint_vel,
                self._actions,
                arm_joint_pos_rel,
            ],
            dim=-1
        )


        return {
            "policy": obs
        }


    def _get_rewards(
        self
    ) -> torch.Tensor:

        cmd_magnitude = torch.norm(
            self._commands[
                :,
                :2
            ],
            dim=1
        )


        actual_vel_xy = torch.norm(
            self._robot.data.root_lin_vel_b[
                :,
                :2
            ],
            dim=1
        )


        is_standing = (
            cmd_magnitude
            < 0.1
        )


        lin_vel_error = torch.sum(
            torch.square(
                self._commands[
                    :,
                    :2
                ]
                - self._robot.data.root_lin_vel_b[
                    :,
                    :2
                ]
            ),
            dim=1
        )


        lin_vel_tracking = torch.exp(
            -lin_vel_error / 0.25
        )


        lin_vel_error_penalty = (
            lin_vel_error
        )


        ang_vel_error = torch.square(
            self._commands[
                :,
                2
            ]
            - self._robot.data.root_ang_vel_b[
                :,
                2
            ]
        )


        ang_vel_tracking = torch.exp(
            -ang_vel_error / 0.25
        )


        ang_vel_error_penalty = (
            ang_vel_error
        )


        standing_penalty = (
            actual_vel_xy
            * is_standing.float()
        )


        feet_ids_tensor = torch.tensor(
            [
                self._lf_foot_idx,
                self._rf_foot_idx,
                self._lh_foot_idx,
                self._rh_foot_idx
            ],
            device=self.device
        )


        first_contact = (
            self._contact_sensor.compute_first_contact(
                self.step_dt
            )[
                :,
                feet_ids_tensor
            ]
        )


        last_air_time = (
            self._contact_sensor.data.last_air_time[
                :,
                feet_ids_tensor
            ]
        )


        avg_air_time = torch.mean(
            last_air_time,
            dim=1
        )


        standing_air_time_penalty = (
            avg_air_time
            * is_standing.float()
        )


        z_vel_penalty = torch.square(
            self._robot.data.root_lin_vel_b[
                :,
                2
            ]
        )


        ang_vel_xy_penalty = torch.sum(
            torch.square(
                self._robot.data.root_ang_vel_b[
                    :,
                    :2
                ]
            ),
            dim=1
        )


        joint_torque_penalty = torch.sum(
            torch.square(
                self._robot.data.applied_torque[
                    :,
                    self._leg_joint_indices
                ]
            ),
            dim=1
        )


        joint_accel_penalty = torch.sum(
            torch.square(
                self._robot.data.joint_acc[
                    :,
                    self._leg_joint_indices
                ]
            ),
            dim=1
        )


        action_rate_penalty = torch.sum(
            torch.square(
                self._actions
                - self._previous_actions
            ),
            dim=1
        )


        is_moving = (
            cmd_magnitude
            > 0.1
        )


        air_time_reward = (
            torch.sum(
                torch.clamp(
                    last_air_time - 0.1,
                    min=0.0
                )
                * first_contact,
                dim=1
            )
            * is_moving.float()
        )


        net_contact_forces = (
            self._contact_sensor.data.net_forces_w_history
        )


        is_contact = (
            torch.max(
                torch.norm(
                    net_contact_forces[
                        :,
                        :,
                        self._undesired_contact_body_ids
                    ],
                    dim=-1
                ),
                dim=1
            )[0]
            > 1.0
        )


        contacts = torch.sum(
            is_contact,
            dim=1
        )


        flat_orientation = torch.sum(
            torch.square(
                self._robot.data.projected_gravity_b[
                    :,
                    :2
                ]
            ),
            dim=1
        )


        rewards = {

            "lin_vel_tracking":
                lin_vel_tracking
                * self.cfg.lin_vel_tracking_scale
                * self.step_dt,

            "lin_vel_error":
                lin_vel_error_penalty
                * self.cfg.lin_vel_error_scale
                * self.step_dt,

            "ang_vel_tracking":
                ang_vel_tracking
                * self.cfg.ang_vel_tracking_scale
                * self.step_dt,

            "ang_vel_error":
                ang_vel_error_penalty
                * self.cfg.ang_vel_error_scale
                * self.step_dt,


            "standing_penalty":
                standing_penalty
                * self.cfg.standing_penalty_scale
                * self.step_dt,

            "standing_air_time_penalty":
                standing_air_time_penalty
                * self.cfg.standing_air_time_penalty_scale
                * self.step_dt,


            "z_vel_penalty":
                z_vel_penalty
                * self.cfg.z_vel_penalty_scale
                * self.step_dt,

            "ang_vel_xy_penalty":
                ang_vel_xy_penalty
                * self.cfg.ang_vel_xy_penalty_scale
                * self.step_dt,

            "joint_torque_penalty":
                joint_torque_penalty
                * self.cfg.joint_torque_penalty_scale
                * self.step_dt,

            "joint_accel_penalty":
                joint_accel_penalty
                * self.cfg.joint_accel_penalty_scale
                * self.step_dt,

            "action_rate_penalty":
                action_rate_penalty
                * self.cfg.action_rate_penalty_scale
                * self.step_dt,

            "feet_air_time":
                air_time_reward
                * self.cfg.feet_air_time_scale
                * self.step_dt,

            "undesired_contacts":
                contacts
                * self.cfg.undesired_contact_scale
                * self.step_dt,

            "flat_orientation":
                flat_orientation
                * self.cfg.flat_orientation_scale
                * self.step_dt,
        }


        reward = torch.sum(
            torch.stack(
                list(
                    rewards.values()
                )
            ),
            dim=0
        )


        self._reward_accumulator += (
            torch.mean(
                reward
            ).item()
        )


        self._velocity_accumulator += (
            torch.mean(
                actual_vel_xy
            ).item()
        )


        self._height_accumulator += (
            torch.mean(
                self._robot.data.root_pos_w[
                    :,
                    2
                ]
            ).item()
        )


        self._tracking_error_accumulator += (
            torch.mean(
                lin_vel_error
            ).item()
        )


        if (
            self._step_count
            - self._last_log_step
            >= 5000
        ):

            steps_elapsed = (
                self._step_count
                - self._last_log_step
            )


            print(
                f"\n{'='*80}"
            )


            print(
                f"STEP: {self._step_count:,} | "
                f"Episodes: {self._episode_count:,}"
            )


            print(
                f"{'='*80}"
            )


            avg_reward = (
                self._reward_accumulator
                / steps_elapsed
            )


            avg_velocity = (
                self._velocity_accumulator
                / steps_elapsed
            )


            avg_height = (
                self._height_accumulator
                / steps_elapsed
            )


            avg_tracking_error = (
                self._tracking_error_accumulator
                / steps_elapsed
            )


            standing_ratio = torch.mean(
                (
                    cmd_magnitude
                    < 0.1
                ).float()
            ).item()


            print(
                f"\n📊 MÉTRICAS PROMEDIO:"
            )


            print(
                f"  • Reward Total:        "
                f"{avg_reward:+.4f}"
            )


            print(
                f"  • Velocidad (XY):      "
                f"{avg_velocity:.3f} m/s"
            )


            print(
                f"  • Altura Base:         "
                f"{avg_height:.3f} m"
            )


            print(
                f"  • Ratio Standing:      "
                f"{standing_ratio:.1%} "
                f"(target: ~35%)"
            )


            print(
                f"  • Tracking Error (L2): "
                f"{avg_tracking_error:.4f} "
                f"(target: <0.05)"
            )


            print(
                f"\n🎯 REWARDS BREAKDOWN:"
            )


            for key, value in rewards.items():

                avg_component = (
                    torch.mean(
                        value
                    ).item()
                )


                symbol = (
                    "✓"
                    if avg_component > 0
                    else "✗"
                )


                if "standing" in key:

                    print(
                        f"  {symbol} 🆕 "
                        f"{key:.<28} "
                        f"{avg_component:+.6f}"
                    )

                else:

                    print(
                        f"  {symbol} "
                        f"{key:.<30} "
                        f"{avg_component:+.6f}"
                    )


            print(
                f"\n📈 MÉTRICAS ADICIONALES:"
            )


            avg_cmd_magnitude = (
                torch.mean(
                    cmd_magnitude
                ).item()
            )


            overall_avg_air_time = (
                torch.mean(
                    avg_air_time
                ).item()
            )


            print(
                f"  • Comando Vel Avg:     "
                f"{avg_cmd_magnitude:.3f} m/s"
            )


            print(
                f"  • Action Rate:         "
                f"{torch.mean(action_rate_penalty).item():.3f}"
            )


            print(
                f"  • Air Time Avg:        "
                f"{overall_avg_air_time:.3f} s"
            )


            print(
                f"  • Contactos Ind.:      "
                f"{torch.mean(contacts.float()).item():.3f}"
            )


            if standing_ratio > 0.1:

                standing_envs = (
                    cmd_magnitude
                    < 0.1
                )


                if torch.any(
                    standing_envs
                ):

                    avg_standing_vel = (
                        torch.mean(
                            actual_vel_xy[
                                standing_envs
                            ]
                        ).item()
                    )


                    avg_standing_air = (
                        torch.mean(
                            avg_air_time[
                                standing_envs
                            ]
                        ).item()
                    )


                    print(
                        f"  • Standing Vel Avg:    "
                        f"{avg_standing_vel:.4f} m/s "
                        f"(target: <0.05)"
                    )


                    print(
                        f"  • Standing Air Time:   "
                        f"{avg_standing_air:.3f} s "
                        f"(target: <0.06)"
                    )


            print(
                f"{'='*80}\n"
            )


            self._reward_accumulator = 0.0

            self._velocity_accumulator = 0.0

            self._height_accumulator = 0.0

            self._tracking_error_accumulator = 0.0

            self._last_log_step = (
                self._step_count
            )


        for key, value in rewards.items():

            self._episode_sums[
                key
            ] += value


        return reward


    def _get_dones(
        self
    ) -> tuple[
        torch.Tensor,
        torch.Tensor
    ]:

        time_out = (
            self.episode_length_buf
            >= self.max_episode_length - 1
        )


        net_contact_forces = (
            self._contact_sensor.data.net_forces_w_history
        )


        died = torch.any(
            torch.max(
                torch.norm(
                    net_contact_forces[
                        :,
                        :,
                        self._base_id
                    ],
                    dim=-1
                ),
                dim=1
            )[0]
            > 1.0,
            dim=1
        )


        return (
            died,
            time_out
        )


    def _reset_idx(
        self,
        env_ids: torch.Tensor | None
    ):

        if (
            env_ids is None
            or len(env_ids) == self.num_envs
        ):

            env_ids = (
                self._robot._ALL_INDICES
            )


        if len(env_ids) > 0:

            self._episode_count += len(
                env_ids
            )


        self._robot.reset(
            env_ids
        )


        super()._reset_idx(
            env_ids
        )


        if (
            len(env_ids)
            == self.num_envs
        ):

            self.episode_length_buf[:] = (
                torch.randint_like(
                    self.episode_length_buf,
                    high=int(
                        self.max_episode_length
                    )
                )
            )


        self._actions[
            env_ids
        ] = 0.0


        self._previous_actions[
            env_ids
        ] = 0.0


        self._command_counter[
            env_ids
        ] = 0


        env_mask = torch.zeros(
            self.num_envs,
            dtype=torch.bool,
            device=self.device
        )


        env_mask[
            env_ids
        ] = True


        self._resample_commands(
            env_mask
        )


        joint_pos = (
            self._robot.data.default_joint_pos[
                env_ids
            ].clone()
        )


        joint_vel = (
            self._robot.data.default_joint_vel[
                env_ids
            ].clone()
        )


        default_root_state = (
            self._robot.data.default_root_state[
                env_ids
            ].clone()
        )


        default_root_state[
            :,
            :3
        ] += (
            self._terrain.env_origins[
                env_ids
            ]
        )


        arm_noise = (
            torch.rand(
                len(env_ids),
                len(self._arm_joint_indices),
                device=self.device
            )
            - 0.5
        ) * 1.2


        joint_pos[
            :,
            self._arm_joint_indices
        ] += arm_noise


        self._robot.write_root_pose_to_sim(
            default_root_state[
                :,
                :7
            ],
            env_ids
        )


        self._robot.write_root_velocity_to_sim(
            default_root_state[
                :,
                7:
            ],
            env_ids
        )


        self._robot.write_joint_state_to_sim(
            joint_pos,
            joint_vel,
            None,
            env_ids
        )


        extras = dict()


        for key in self._episode_sums.keys():

            episodic_sum_avg = torch.mean(
                self._episode_sums[
                    key
                ][
                    env_ids
                ]
            )


            extras[
                "Episode_Reward/"
                + key
            ] = (
                episodic_sum_avg
                / self.max_episode_length_s
            )


            self._episode_sums[
                key
            ][
                env_ids
            ] = 0.0


        self.extras[
            "log"
        ] = dict()


        self.extras[
            "log"
        ].update(
            extras
        )


        extras = dict()


        extras[
            "Episode_Termination/base_contact"
        ] = torch.count_nonzero(
            self.reset_terminated[
                env_ids
            ]
        ).item()


        extras[
            "Episode_Termination/time_out"
        ] = torch.count_nonzero(
            self.reset_time_outs[
                env_ids
            ]
        ).item()


        self.extras[
            "log"
        ].update(
            extras
        )
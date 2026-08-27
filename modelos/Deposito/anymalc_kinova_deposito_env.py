import torch

import math

from isaaclab.envs import DirectRLEnv

from isaaclab.assets import (
    Articulation,
    RigidObject,
)

from isaaclab.sensors import ContactSensor

import isaaclab.sim as sim_utils

import isaaclab.utils.math as tf


from .anymalc_kinova_deposito_env_cfg import (
    AnymalcKinovaDepositoEnvCfg
)

from .joint_mapping import (
    get_leg_joint_indices,
    get_arm_joint_indices,
    get_gripper_joint_indices,
)


class AnymalcKinovaDepositoEnv(
    DirectRLEnv
):

    cfg: AnymalcKinovaDepositoEnvCfg


    def __init__(
        self,
        cfg: AnymalcKinovaDepositoEnvCfg,
        render_mode: str | None = None,
        **kwargs
    ):

        super().__init__(
            cfg=cfg,
            render_mode=render_mode,
            **kwargs
        )


        self._leg_joint_indices = (
            get_leg_joint_indices(
                self._robot,
                self.device
            )
        )


        self._arm_joint_indices = (
            get_arm_joint_indices(
                self._robot,
                self.device
            )
        )


        self._gripper_joint_indices = (
            get_gripper_joint_indices(
                self._robot,
                self.device
            )
        )


        for i, name in enumerate(
            self._robot.body_names
        ):

            if "j2n6s300_link_6" in name.lower():

                self._end_effector_body_id = i

                break


        self.p_carry_defaults = torch.tensor(
            [
                0.0,
                3.8,
                2.6,
                0.0,
                2.2,
                0.0
            ],
            device=self.device
        )


        self._smoothed_arm_target = torch.zeros(
            self.num_envs,
            6,
            device=self.device
        )


        self._processed_actions = torch.zeros(
            self.num_envs,
            self._robot.num_joints,
            device=self.device
        )


        self._frames_since_reset = torch.zeros(
            self.num_envs,
            dtype=torch.long,
            device=self.device
        )


        self._global_step_count = 0

        self._acumulado_exitos = 0

        self._acumulado_fracasos = 0

        self._acumulado_episodios = 0


    def _setup_scene(
        self
    ):

        self._robot = Articulation(
            self.cfg.robot
        )


        self.scene.articulations[
            "robot"
        ] = self._robot


        self._caja = RigidObject(
            self.cfg.caja
        )


        self.scene.rigid_objects[
            "caja"
        ] = self._caja


        self._estante = RigidObject(
            self.cfg.estante
        )


        self.scene.rigid_objects[
            "estante"
        ] = self._estante


        self._marcador_deposito = RigidObject(
            self.cfg.marcador_deposito
        )


        self.scene.rigid_objects[
            "marcador_deposito"
        ] = self._marcador_deposito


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


    def _reset_idx(
        self,
        env_ids: torch.Tensor
    ):

        super()._reset_idx(
            env_ids
        )


        self._caja.reset(
            env_ids
        )


        self._frames_since_reset[
            env_ids
        ] = 0


        env_origins = (
            self._terrain.env_origins[
                env_ids
            ]
        )


        root_state = (
            self._robot.data.default_root_state[
                env_ids
            ].clone()
        )


        root_state[
            :,
            :3
        ] += env_origins


        self._robot.write_root_pose_to_sim(
            root_state[
                :,
                :7
            ],
            env_ids
        )


        self._robot.write_root_velocity_to_sim(
            root_state[
                :,
                7:
            ],
            env_ids
        )


        joint_pos = (
            self._robot.data.default_joint_pos[
                env_ids
            ].clone()
        )


        ruido_brazo = (
            torch.rand(
                len(env_ids),
                6,
                device=self.device
            )
            - 0.5
        ) * 0.4


        pose_inicial = (
            self.p_carry_defaults
            + ruido_brazo
        )


        joint_pos[
            :,
            self._arm_joint_indices
        ] = pose_inicial


        self._smoothed_arm_target[
            env_ids
        ] = pose_inicial.clone()


        joint_pos[
            :,
            self._gripper_joint_indices
        ] = 0.65


        self._robot.write_joint_state_to_sim(
            joint_pos,
            torch.zeros_like(joint_pos),
            env_ids=env_ids
        )


    def _pre_physics_step(
        self,
        actions: torch.Tensor
    ):

        self.actions = actions.clone()


    def _apply_action(
        self
    ):

        actions = self.actions

        self._frames_since_reset += 1


        acciones_brazo = (
            actions[
                :,
                :6
            ]
        )


        comando_gripper_crudo = (
            actions[
                :,
                6
            ].unsqueeze(1)
        )


        comando_gripper = (
            (
                comando_gripper_crudo
                + 1.0
            )
            / 2.0
            * 1.2
        )


        comando_gripper = torch.clamp(
            comando_gripper,
            0.0,
            0.65
        )


        target_brazo = (
            self.p_carry_defaults
            + acciones_brazo * 3.14
        )


        self._processed_actions[
            :,
            self._arm_joint_indices
        ] = target_brazo


        self._processed_actions[
            :,
            self._gripper_joint_indices
        ] = (
            comando_gripper.expand(
                -1,
                len(
                    self._gripper_joint_indices
                )
            )
        )


        self._processed_actions[
            :,
            self._leg_joint_indices
        ] = (
            self._robot.data.default_joint_pos[
                :,
                self._leg_joint_indices
            ]
        )


        self._robot.set_joint_position_target(
            self._processed_actions
        )


        gripper_actual = (
            self._robot.data.joint_pos[
                :,
                self._gripper_joint_indices[0]
            ]
        )


        esta_agarrada = (
            gripper_actual > 0.1
        )


        periodo_inicial = (
            self._frames_since_reset <= 50
        )


        sticky_mask = (
            periodo_inicial
            | esta_agarrada
        )


        if sticky_mask.any():

            env_ids_to_fix = (
                sticky_mask
                .nonzero(
                    as_tuple=False
                )
                .flatten()
            )


            eef_pos = (
                self._robot.data.body_pos_w[
                    env_ids_to_fix,
                    self._end_effector_body_id
                ]
            )


            eef_quat = (
                self._robot.data.body_quat_w[
                    env_ids_to_fix,
                    self._end_effector_body_id
                ]
            )


            palm_offset = torch.tensor(
                [
                    0.0,
                    0.0,
                    -0.19
                ],
                device=self.device
            ).repeat(
                len(env_ids_to_fix),
                1
            )


            offset_world = tf.quat_apply(
                eef_quat,
                palm_offset
            )


            target_box_pos = (
                eef_pos
                + offset_world
            )


            caja_state = (
                self._caja.data.default_root_state[
                    env_ids_to_fix
                ].clone()
            )


            caja_state[
                :,
                :3
            ] = target_box_pos


            caja_state[
                :,
                3:7
            ] = eef_quat


            self._caja.write_root_pose_to_sim(
                caja_state[
                    :,
                    :7
                ],
                env_ids_to_fix
            )


            self._caja.write_root_velocity_to_sim(
                torch.zeros_like(
                    caja_state[
                        :,
                        7:
                    ]
                ),
                env_ids_to_fix
            )


    def _get_observations(
        self
    ) -> dict:

        arm_pos = (
            self._robot.data.joint_pos[
                :,
                self._arm_joint_indices
            ]
        )


        arm_vel = (
            self._robot.data.joint_vel[
                :,
                self._arm_joint_indices
            ]
        )


        gripper_pos = (
            self._robot.data.joint_pos[
                :,
                self._gripper_joint_indices[0]
            ].unsqueeze(1)
        )


        env_origins = (
            self._terrain.env_origins
        )


        caja_pos_local = (
            self._caja.data.root_pos_w[
                :,
                :3
            ]
            - env_origins
        )


        target_pos_local = (
            self._marcador_deposito.data.root_pos_w[
                :,
                :3
            ]
            - env_origins
        )


        vector_distancia = (
            target_pos_local
            - caja_pos_local
        )


        obs = torch.cat(
            [
                arm_pos,
                arm_vel,
                gripper_pos,
                caja_pos_local,
                target_pos_local,
                vector_distancia
            ],
            dim=-1
        )


        obs = torch.nan_to_num(
            obs,
            nan=0.0,
            posinf=0.0,
            neginf=0.0
        )


        return {
            "policy": obs
        }


    def _get_rewards(
        self
    ) -> torch.Tensor:

        caja_pos = (
            self._caja.data.root_pos_w[
                :,
                :3
            ]
        )


        target_pos = (
            self._marcador_deposito.data.root_pos_w[
                :,
                :3
            ]
        )


        eef_pos = (
            self._robot.data.body_pos_w[
                :,
                self._end_effector_body_id
            ]
        )


        gripper_pos = (
            self._robot.data.joint_pos[
                :,
                self._gripper_joint_indices[0]
            ]
        )


        dist_to_target = torch.norm(
            caja_pos - target_pos,
            dim=1
        )


        dist_caja_mano = torch.norm(
            caja_pos - eef_pos,
            dim=1
        )


        caja_z = caja_pos[
            :,
            2
        ]


        en_zona_deposito = (
            dist_to_target <= 0.05
        )


        gripper_abierto = (
            gripper_pos < 0.1
        )


        caida_al_piso = (
            caja_z < 0.3
        )


        se_escapo = (
            dist_caja_mano > 0.30
        )


        se_abrio_lejos = (
            gripper_abierto
            & ~en_zona_deposito
        )


        periodo_gracia = (
            self._frames_since_reset <= 50
        )


        fracaso_critico = (
            (
                caida_al_piso
                | se_escapo
                | se_abrio_lejos
            )
            & ~periodo_gracia
        )


        reward_acercamiento = (
            1.0
            / (
                1.0
                + (
                    dist_to_target
                    * 5.0
                )
            )
        )


        reward_mantener_cerrado = torch.where(
            ~en_zona_deposito,
            gripper_pos * 0.5,
            0.0
        )


        bono_entrar_zona = torch.where(
            en_zona_deposito,
            1.0,
            0.0
        )


        reward_abrir_gripper = torch.where(
            en_zona_deposito,
            (
                0.65
                - torch.clamp(
                    gripper_pos,
                    0.0,
                    0.65
                )
            ) * 4.0,
            0.0
        )


        penalty_tiempo = torch.full_like(
            reward_acercamiento,
            -0.5
        )


        penalty_fracaso = torch.where(
            fracaso_critico,
            -50.0,
            0.0
        )


        atravesando_chasis = (
            (caja_z < 0.45)
            & (
                dist_to_target > 0.20
            )
        )


        penalty_postura = torch.where(
            atravesando_chasis,
            -5.0,
            0.0
        )


        exito = (
            en_zona_deposito
            & gripper_abierto
        )


        bonus_soltar = torch.where(
            exito,
            5000.0,
            0.0
        )


        total_reward = (
            reward_acercamiento
            +
            reward_mantener_cerrado
            +
            bono_entrar_zona
            +
            reward_abrir_gripper
            +
            penalty_tiempo
            +
            penalty_fracaso
            +
            penalty_postura
            +
            bonus_soltar
        )


        self._global_step_count += 1

        self._acumulado_exitos += (
            exito.sum().item()
        )

        self._acumulado_fracasos += (
            fracaso_critico.sum().item()
        )

        self._acumulado_episodios += (
            (
                exito
                | fracaso_critico
            )
            .sum()
            .item()
        )


        self.extras[
            "log"
        ] = {

            "metricas_P4/distancia_media":
                torch.mean(
                    dist_to_target
                ).item(),

            "metricas_P4/distancia_minima":
                torch.min(
                    dist_to_target
                ).item(),

            "metricas_P4/recompensa_media":
                torch.mean(
                    total_reward
                ).item(),
        }


        if (
            self._global_step_count
            % 500
            == 0
        ):

            dist_media = (
                self.extras[
                    "log"
                ][
                    "metricas_P4/distancia_media"
                ]
            )


            dist_min = (
                self.extras[
                    "log"
                ][
                    "metricas_P4/distancia_minima"
                ]
            )


            rew_media = (
                self.extras[
                    "log"
                ][
                    "metricas_P4/recompensa_media"
                ]
            )


            if self._acumulado_episodios > 0:

                t_exito = (
                    self._acumulado_exitos
                    / self._acumulado_episodios
                ) * 100.0


                t_fracaso = (
                    self._acumulado_fracasos
                    / self._acumulado_episodios
                ) * 100.0


            else:

                t_exito = 0.0

                t_fracaso = 0.0


            print(
                "\n"
                + "=" * 60
            )


            print(
                f"REPORTE DE ENTRENAMIENTO | "
                f"Step: {self._global_step_count}"
            )


            print(
                f"Dist a Meta    : "
                f"Media {dist_media:.3f}m | "
                f"Mejor perro: {dist_min:.3f}m"
            )


            print(
                f"Recompensa     : "
                f"Media {rew_media:.3f}"
            )


            print(
                f"TASA DE EXITO  : "
                f"{t_exito:.2f}%"
            )


            print(
                f"TASA FRACASO   : "
                f"{t_fracaso:.2f}%"
            )


            print(
                f"Episodios ventana: "
                f"{self._acumulado_episodios}"
            )


            print(
                "=" * 60
                + "\n"
            )


            self._acumulado_exitos = 0

            self._acumulado_fracasos = 0

            self._acumulado_episodios = 0


        return total_reward


    def _get_dones(
        self
    ) -> tuple[
        torch.Tensor,
        torch.Tensor
    ]:

        caja_pos = (
            self._caja.data.root_pos_w[
                :,
                :3
            ]
        )


        eef_pos = (
            self._robot.data.body_pos_w[
                :,
                self._end_effector_body_id
            ]
        )


        target_pos = (
            self._marcador_deposito.data.root_pos_w[
                :,
                :3
            ]
        )


        gripper_pos = (
            self._robot.data.joint_pos[
                :,
                self._gripper_joint_indices[0]
            ]
        )


        dist_to_target = torch.norm(
            caja_pos - target_pos,
            dim=1
        )


        dist_caja_mano = torch.norm(
            caja_pos - eef_pos,
            dim=1
        )


        caja_z = caja_pos[
            :,
            2
        ]


        en_zona_deposito = (
            dist_to_target <= 0.05
        )


        gripper_abierto = (
            gripper_pos < 0.1
        )


        caida_al_piso = (
            caja_z < 0.3
        )


        se_escapo = (
            dist_caja_mano > 0.30
        )


        se_abrio_lejos = (
            gripper_abierto
            & ~en_zona_deposito
        )


        periodo_gracia = (
            self._frames_since_reset <= 50
        )


        fracaso_critico = (
            (
                caida_al_piso
                | se_escapo
                | se_abrio_lejos
            )
            & ~periodo_gracia
        )


        exito = (
            en_zona_deposito
            & gripper_abierto
        )


        died = (
            fracaso_critico
            | exito
        )


        time_out = (
            self.episode_length_buf
            >= self.max_episode_length - 1
        )


        return (
            died,
            time_out
        )
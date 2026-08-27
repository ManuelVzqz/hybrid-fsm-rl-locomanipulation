from __future__ import annotations

import math

import torch
import torch.nn as nn

import isaaclab.utils.math as tf
import isaaclab.sim as sim_utils

from isaaclab.assets import (
    Articulation,
    RigidObject,
)

from isaaclab.envs import DirectRLEnv

from isaaclab.sensors import ContactSensor

from .anymalc_transporte_multicaja_sa_env_cfg import (
    AnymalcTransporteMulticajaSaEnvCfg
)

from .joint_mapping import (
    get_leg_joint_indices,
    get_arm_joint_indices,
    get_gripper_joint_indices,
)


class LowLevelPolicy(nn.Module):

    def __init__(
        self,
        num_observations: int = 55,
        num_actions: int = 12,
    ):

        super().__init__()

        self.net_container = nn.Sequential(
            nn.Linear(
                num_observations,
                64,
            ),
            nn.ELU(),
            nn.Linear(
                64,
                64,
            ),
            nn.ELU(),
        )

        self.policy_layer = nn.Linear(
            64,
            num_actions,
        )

        self.log_std_parameter = nn.Parameter(
            torch.zeros(
                num_actions
            )
        )


    def forward(
        self,
        obs: torch.Tensor,
    ) -> torch.Tensor:

        return self.policy_layer(
            self.net_container(
                obs
            )
        )


    def act(
        self,
        obs: torch.Tensor,
        deterministic: bool = True,
    ):

        mean = self.forward(
            obs
        )

        if deterministic:

            return (
                mean,
                None,
                {},
            )

        distribution = torch.distributions.Normal(
            mean,
            torch.exp(
                self.log_std_parameter
            ),
        )

        return (
            distribution.sample(),
            None,
            {},
        )


class PickupPolicy(nn.Module):

    def __init__(
        self,
        num_observations: int = 28,
        num_actions: int = 7,
    ):

        super().__init__()

        self.net_container = nn.Sequential(
            nn.Linear(
                num_observations,
                512,
            ),
            nn.ELU(),
            nn.Linear(
                512,
                256,
            ),
            nn.ELU(),
            nn.Linear(
                256,
                128,
            ),
            nn.ELU(),
        )

        self.policy_layer = nn.Linear(
            128,
            num_actions,
        )

        self.log_std_parameter = nn.Parameter(
            torch.zeros(
                num_actions
            )
        )


    def forward(
        self,
        obs: torch.Tensor,
    ) -> torch.Tensor:

        return self.policy_layer(
            self.net_container(
                obs
            )
        )


    def act(
        self,
        obs: torch.Tensor,
        deterministic: bool = True,
    ):

        mean = self.forward(
            obs
        )

        if deterministic:

            return (
                mean,
                None,
                {},
            )

        distribution = torch.distributions.Normal(
            mean,
            torch.exp(
                self.log_std_parameter
            ),
        )

        return (
            distribution.sample(),
            None,
            {},
        )


class DepositPolicy(nn.Module):

    def __init__(
        self,
        num_observations: int = 22,
        num_actions: int = 7,
    ):

        super().__init__()

        self.net_container = nn.Sequential(
            nn.Linear(
                num_observations,
                512,
            ),
            nn.ELU(),
            nn.Linear(
                512,
                256,
            ),
            nn.ELU(),
            nn.Linear(
                256,
                128,
            ),
            nn.ELU(),
        )

        self.policy_layer = nn.Linear(
            128,
            num_actions,
        )

        self.log_std_parameter = nn.Parameter(
            torch.zeros(
                num_actions
            )
        )


    def forward(
        self,
        obs: torch.Tensor,
    ) -> torch.Tensor:

        return self.policy_layer(
            self.net_container(
                obs
            )
        )


    def act(
        self,
        obs: torch.Tensor,
        deterministic: bool = True,
    ):

        mean = self.forward(
            obs
        )

        if deterministic:

            return (
                mean,
                None,
                {},
            )

        distribution = torch.distributions.Normal(
            mean,
            torch.exp(
                self.log_std_parameter
            )
        )

        return (
            distribution.sample(),
            None,
            {},
        )


class AnymalcTransporteMulticajaSaEnv(
    DirectRLEnv
):

    cfg: AnymalcTransporteMulticajaSaEnvCfg


    def __init__(
        self,
        cfg: AnymalcTransporteMulticajaSaEnvCfg,
        render_mode: str | None = None,
        **kwargs,
    ):

        super().__init__(
            cfg=cfg,
            render_mode=render_mode,
            **kwargs,
        )


        self.num_robots = (
            self.cfg.num_robots
        )


        self._N = (
            self.num_envs
            * self.num_robots
        )


        self._flat_idx_by_agent = [

            torch.arange(
                self.num_envs,
                device=self.device,
            )
            * self.num_robots
            + i

            for i in range(
                self.num_robots
            )

        ]


        self._env_idx_flat = (
            torch.arange(
                self.num_envs,
                device=self.device,
            )
            .repeat_interleave(
                self.num_robots
            )
        )


        self._leg_joint_indices = (
            get_leg_joint_indices(
                self._robots[0],
                self.device,
            )
        )


        self._arm_joint_indices = (
            get_arm_joint_indices(
                self._robots[0],
                self.device,
            )
        )


        self._gripper_joint_indices = (
            get_gripper_joint_indices(
                self._robots[0],
                self.device,
            )
        )


        self._frozen_leg_pos = torch.zeros(
            self._N,
            len(
                self._leg_joint_indices
            ),
            device=self.device,
        )


        self._end_effector_body_id = None


        for i, name in enumerate(
            self._robots[0].body_names
        ):

            if (
                "j2n6s300_link_6"
                in name.lower()
            ):

                self._end_effector_body_id = i

                break


        if self._end_effector_body_id is None:

            raise RuntimeError(
                "No se encontró el end-effector "
                "'j2n6s300_link_6' en el robot."
            )


        self._macro_estado = torch.zeros(
            self._N,
            dtype=torch.long,
            device=self.device,
        )


        self._task_phase = torch.zeros(
            self._N,
            dtype=torch.long,
            device=self.device,
        )


        self._time_in_pickup = torch.zeros(
            self._N,
            dtype=torch.float32,
            device=self.device,
        )


        self._previous_low_level_actions = (
            torch.zeros(
                self._N,
                12,
                device=self.device,
            )
        )


        self.p1_arm_defaults = torch.tensor(
            [
                0.0,
                1.57,
                1.57,
                0.0,
                1.57,
                0.0,
            ],
            device=self.device,
        )


        self.p2_arm_defaults = torch.tensor(
            [
                0.0,
                3.8,
                2.6,
                0.0,
                2.2,
                0.0,
            ],
            device=self.device,
        )


        self.p_carry_defaults = torch.tensor(
            [
                0.0,
                3.8,
                2.6,
                0.0,
                2.2,
                0.0,
            ],
            device=self.device,
        )


        self.p3_arm_defaults = torch.tensor(
            [
                0.0,
                3.8,
                2.6,
                0.0,
                2.2,
                0.0,
            ],
            device=self.device,
        )


        self._smoothed_arm_target = (
            self.p1_arm_defaults
            .clone()
            .repeat(
                self._N,
                1,
            )
        )


        self._arm_integral_error = torch.zeros(
            self._N,
            6,
            device=self.device,
        )


        self._p2_contact_frames = torch.zeros(
            self._N,
            dtype=torch.int32,
            device=self.device,
        )


        self._deposit_reference_xy = torch.zeros(
            self._N,
            2,
            device=self.device,
        )


        self.step_counter = 0


        self._cajas_despachadas = torch.zeros(
            self.num_envs,
            dtype=torch.long,
            device=self.device,
        )


        self._load_policies()


    def _load_policies(
        self
    ):

        checkpoint_p1 = torch.load(
            self.cfg.locomotion_checkpoint,
            map_location=self.device,
        )


        self.p1 = LowLevelPolicy(
            num_observations=55,
            num_actions=12,
        ).to(
            self.device
        )


        full_state_dict_p1 = checkpoint_p1.get(
            "policy",
            checkpoint_p1.get(
                "model",
                checkpoint_p1,
            ),
        )


        model_keys_p1 = (
            self.p1.state_dict().keys()
        )


        clean_state_dict_p1 = {

            key: value

            for key, value in (
                full_state_dict_p1.items()
            )

            if key in model_keys_p1

        }


        self.p1.load_state_dict(
            clean_state_dict_p1,
            strict=True,
        )


        self.p1.eval()


        self._p1_obs_mean = None

        self._p1_obs_std = None


        if (
            "state_preprocessor"
            in checkpoint_p1
            and checkpoint_p1[
                "state_preprocessor"
            ] is not None
        ):

            self._p1_obs_mean = (
                checkpoint_p1[
                    "state_preprocessor"
                ][
                    "running_mean"
                ].to(
                    self.device
                )
            )


            self._p1_obs_std = torch.sqrt(
                checkpoint_p1[
                    "state_preprocessor"
                ][
                    "running_variance"
                ]
            ).to(
                self.device
            )


        checkpoint_p2 = torch.load(
            self.cfg.pickup_checkpoint,
            map_location=self.device,
        )


        self.p2 = PickupPolicy(
            num_observations=28,
            num_actions=7,
        ).to(
            self.device
        )


        full_state_dict_p2 = checkpoint_p2.get(
            "policy",
            checkpoint_p2.get(
                "model",
                checkpoint_p2,
            ),
        )


        model_keys_p2 = (
            self.p2.state_dict().keys()
        )


        clean_state_dict_p2 = {

            key.replace(
                "policy.",
                ""
            )
            if key.startswith(
                "policy."
            )
            else key: value

            for key, value in (
                full_state_dict_p2.items()
            )

            if (
                key.replace(
                    "policy.",
                    ""
                )
                if key.startswith(
                    "policy."
                )
                else key
            ) in model_keys_p2

        }


        self.p2.load_state_dict(
            clean_state_dict_p2,
            strict=True,
        )


        self.p2.eval()


        self._p2_obs_mean = None

        self._p2_obs_std = None


        if (
            "state_preprocessor"
            in checkpoint_p2
            and checkpoint_p2[
                "state_preprocessor"
            ] is not None
        ):

            prep = checkpoint_p2[
                "state_preprocessor"
            ]


            if (
                isinstance(
                    prep,
                    dict,
                )
                and "running_mean" in prep
            ):

                self._p2_obs_mean = (
                    prep[
                        "running_mean"
                    ].to(
                        self.device,
                        dtype=torch.float32,
                    )
                )


                self._p2_obs_std = torch.sqrt(
                    prep[
                        "running_variance"
                    ]
                ).to(
                    self.device,
                    dtype=torch.float32,
                )


            elif hasattr(
                prep,
                "running_mean",
            ):

                self._p2_obs_mean = (
                    prep.running_mean.to(
                        self.device,
                        dtype=torch.float32,
                    )
                )


                self._p2_obs_std = torch.sqrt(
                    prep.running_variance
                ).to(
                    self.device,
                    dtype=torch.float32,
                )


        checkpoint_p3 = torch.load(
            self.cfg.deposit_checkpoint,
            map_location=self.device,
        )


        self.p3 = DepositPolicy(
            num_observations=22,
            num_actions=7,
        ).to(
            self.device
        )


        full_state_dict_p3 = checkpoint_p3.get(
            "policy",
            checkpoint_p3.get(
                "model",
                checkpoint_p3,
            ),
        )


        model_keys_p3 = (
            self.p3.state_dict().keys()
        )


        clean_state_dict_p3 = {

            key.replace(
                "policy.",
                ""
            )
            if key.startswith(
                "policy."
            )
            else key: value

            for key, value in (
                full_state_dict_p3.items()
            )

            if (
                key.replace(
                    "policy.",
                    ""
                )
                if key.startswith(
                    "policy."
                )
                else key
            ) in model_keys_p3

        }


        self.p3.load_state_dict(
            clean_state_dict_p3,
            strict=True,
        )


        self.p3.eval()


        self._p3_obs_mean = None

        self._p3_obs_std = None


        if (
            "state_preprocessor"
            in checkpoint_p3
            and checkpoint_p3[
                "state_preprocessor"
            ] is not None
        ):

            prep_p3 = checkpoint_p3[
                "state_preprocessor"
            ]


            if (
                isinstance(
                    prep_p3,
                    dict,
                )
                and "running_mean"
                in prep_p3
            ):

                self._p3_obs_mean = (
                    prep_p3[
                        "running_mean"
                    ].to(
                        self.device,
                        dtype=torch.float32,
                    )
                )


                self._p3_obs_std = torch.sqrt(
                    prep_p3[
                        "running_variance"
                    ]
                ).to(
                    self.device,
                    dtype=torch.float32,
                )


            elif hasattr(
                prep_p3,
                "running_mean",
            ):

                self._p3_obs_mean = (
                    prep_p3.running_mean.to(
                        self.device,
                        dtype=torch.float32,
                    )
                )


                self._p3_obs_std = torch.sqrt(
                    prep_p3.running_variance
                ).to(
                    self.device,
                    dtype=torch.float32,
                )


        for model in (
            self.p1,
            self.p2,
            self.p3,
        ):

            for parameter in model.parameters():

                parameter.requires_grad = False


    def _setup_scene(
        self
    ):

        self._robots = []

        self._cajas = []

        self._marcadores = []

        self._marcadores_deposito = []

        self._contact_sensors = []


        for i in range(
            self.cfg.num_robots
        ):

            robot = Articulation(
                getattr(
                    self.cfg,
                    f"robot_{i}",
                )
            )


            self.scene.articulations[
                f"robot_{i}"
            ] = robot


            self._robots.append(
                robot
            )


            caja = RigidObject(
                getattr(
                    self.cfg,
                    f"caja_{i}",
                )
            )


            self.scene.rigid_objects[
                f"caja_{i}"
            ] = caja


            self._cajas.append(
                caja
            )


            marcador = RigidObject(
                getattr(
                    self.cfg,
                    f"marcador_{i}",
                )
            )


            self.scene.rigid_objects[
                f"marcador_{i}"
            ] = marcador


            self._marcadores.append(
                marcador
            )


            marcador_dep = RigidObject(
                getattr(
                    self.cfg,
                    f"marcador_deposito_{i}",
                )
            )


            self.scene.rigid_objects[
                f"marcador_deposito_{i}"
            ] = marcador_dep


            self._marcadores_deposito.append(
                marcador_dep
            )


            contact_sensor = ContactSensor(
                getattr(
                    self.cfg,
                    f"contact_sensor_{i}",
                )
            )


            self.scene.sensors[
                f"contact_sensor_{i}"
            ] = contact_sensor


            self._contact_sensors.append(
                contact_sensor
            )


        self._robot = (
            self._robots[0]
        )


        self._caja = (
            self._cajas[0]
        )


        self._estante = RigidObject(
            self.cfg.estante
        )


        self.scene.rigid_objects[
            "estante"
        ] = self._estante


        self._almacen_visual = RigidObject(
            self.cfg.almacen_visual
        )


        self.scene.rigid_objects[
            "almacen_visual"
        ] = self._almacen_visual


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
                0.75,
            ),
        )


        light_cfg.func(
            "/World/Light",
            light_cfg,
        )


    def _pre_physics_step(
        self,
        actions: torch.Tensor,
    ):

        self.step_counter += 1


        previous_macro_estado = (
            self._macro_estado.clone()
        )


        self._s_root_pos = self._stack_agents(
            [
                robot.data.root_pos_w[
                    :,
                    :3,
                ]

                for robot in self._robots
            ]
        )


        self._s_root_yaw = self._stack_agents(
            [

                (
                    robot.data.heading_w.squeeze(-1)

                    if robot.data.heading_w.dim() > 1

                    else robot.data.heading_w

                ).unsqueeze(-1)

                for robot in self._robots

            ]
        ).squeeze(-1)


        self._s_joint_pos = self._stack_agents(
            [
                robot.data.joint_pos

                for robot in self._robots
            ]
        )


        self._s_joint_vel = self._stack_agents(
            [
                robot.data.joint_vel

                for robot in self._robots
            ]
        )


        self._s_default_joint_pos = (
            self._stack_agents(
                [
                    robot.data.default_joint_pos

                    for robot in self._robots
                ]
            )
        )


        self._s_ee_pos = self._stack_agents(
            [

                robot.data.body_pos_w[
                    :,
                    self._end_effector_body_id,
                    :,
                ]

                for robot in self._robots

            ]
        )


        self._s_ee_quat = self._stack_agents(
            [

                robot.data.body_quat_w[
                    :,
                    self._end_effector_body_id,
                    :,
                ]

                for robot in self._robots

            ]
        )


        self._s_root_lin_vel_b = (
            self._stack_agents(
                [
                    robot.data.root_lin_vel_b

                    for robot in self._robots
                ]
            )
        )


        self._s_root_ang_vel_b = (
            self._stack_agents(
                [
                    robot.data.root_ang_vel_b

                    for robot in self._robots
                ]
            )
        )


        self._s_projected_gravity_b = (
            self._stack_agents(
                [
                    robot.data.projected_gravity_b

                    for robot in self._robots
                ]
            )
        )


        self._s_box_pos3d = self._stack_agents(
            [

                caja.data.root_pos_w[
                    :,
                    :3,
                ]

                for caja in self._cajas

            ]
        )


        self._s_marcador_deposito_pos3d = (
            self._stack_agents(
                [

                    marcador.data.root_pos_w[
                        :,
                        :3,
                    ]

                    for marcador
                    in self._marcadores_deposito

                ]
            )
        )


        robot_pos3d = self._s_root_pos

        robot_pos = robot_pos3d[
            :,
            :2,
        ]

        robot_yaw = self._s_root_yaw


        box_pos3d = self._s_box_pos3d

        box_pos = box_pos3d[
            :,
            :2,
        ]


        marcador_pos_xy = self._stack_agents(
            [

                marcador.data.root_pos_w[
                    :,
                    :2,
                ]

                for marcador in self._marcadores

            ]
        )


        pos_estante_xy = (
            self._estante.data.root_pos_w[
                :,
                :2
            ]
            .unsqueeze(1)
            .expand(
                -1,
                self.num_robots,
                -1,
            )
            .reshape(
                self._N,
                2,
            )
        )


        rel_vec_caja = (
            box_pos
            - robot_pos
        )


        distancia_caja = torch.norm(
            rel_vec_caja,
            dim=1,
        )


        rel_vec_estante = (
            pos_estante_xy
            - robot_pos
        )


        distancia_estante = torch.norm(
            rel_vec_estante,
            dim=1,
        )


        rel_vec_marcador = (
            marcador_pos_xy
            - robot_pos
        )


        distancia_marcador = torch.norm(
            rel_vec_marcador,
            dim=1,
        )


        repulsion_xy, min_dist_otro_agente = (
            self._compute_repulsion(
                robot_pos,
                robot_yaw,
            )
        )


        mask_objetivo_caja = (
            self._macro_estado <= 3
        )


        mask_objetivo_marcador = (
            self._macro_estado == 4
        )


        target_vec_base = torch.where(

            mask_objetivo_caja.unsqueeze(
                1
            ).expand(
                -1,
                2,
            ),

            rel_vec_caja,

            torch.where(

                mask_objetivo_marcador.unsqueeze(
                    1
                ).expand(
                    -1,
                    2,
                ),

                rel_vec_marcador,

                rel_vec_estante,

            ),

        )


        distancia_target = torch.norm(
            target_vec_base,
            dim=1,
        )


        target_vec_nav = (
            target_vec_base
            + repulsion_xy
        )


        angulo_target_global = torch.atan2(
            target_vec_nav[
                :,
                1,
            ],
            target_vec_nav[
                :,
                0,
            ],
        )


        angulo_relativo = (
            angulo_target_global
            - robot_yaw
        )


        angulo_relativo = torch.atan2(
            torch.sin(
                angulo_relativo
            ),
            torch.cos(
                angulo_relativo
            ),
        )


        angle_offset = torch.where(

            self._macro_estado == 4,

            torch.zeros_like(
                robot_yaw
            ),

            torch.full_like(
                robot_yaw,
                math.pi / 2,
            ),

        )


        error_angulo_final = (
            angulo_relativo
            - angle_offset
        )


        error_angulo_final = torch.atan2(
            torch.sin(
                error_angulo_final
            ),
            torch.cos(
                error_angulo_final
            ),
        )


        arm_pos_fisico = self._s_joint_pos[
            :,
            self._arm_joint_indices,
        ]


        arm_vel_fisico = self._s_joint_vel[
            :,
            self._arm_joint_indices,
        ]


        error_brazo_p2 = torch.norm(
            arm_pos_fisico
            - self.p2_arm_defaults,
            dim=1,
        )


        error_brazo_carry = torch.norm(
            arm_pos_fisico
            - self.p_carry_defaults,
            dim=1,
        )


        error_brazo_p3 = torch.norm(
            arm_pos_fisico
            - self.p3_arm_defaults,
            dim=1,
        )


        vel_brazo_fisico = torch.norm(
            arm_vel_fisico,
            dim=1,
        )


        llegamos_caja = (

            (
                distancia_caja
                <= 0.53
            )

            & (

                distancia_caja
                >= 0.48

            )

            & (

                torch.abs(
                    error_angulo_final
                )

                < 0.05

            )

        )


        recien_llegados = (

            (
                self._macro_estado
                == 0
            )

            & llegamos_caja

        )


        self._macro_estado = torch.where(

            recien_llegados,

            1,

            self._macro_estado,

        )


        brazo_p2_listo = (

            (
                error_brazo_p2
                < 0.05
            )

            & (
                vel_brazo_fisico
                < 0.05
            )

        )


        self._macro_estado = torch.where(

            (
                self._macro_estado
                == 1
            )
            & brazo_p2_listo,

            2,

            self._macro_estado,

        )


        box_lifted = (
            box_pos3d[
                :,
                2,
            ]
            > 0.45
        )


        termino_p2 = (

            (
                self._macro_estado
                == 2
            )

            & box_lifted

        )


        self._macro_estado = torch.where(

            termino_p2,

            3,

            self._macro_estado,

        )


        brazo_carry_listo = (

            (
                self._macro_estado
                == 3
            )

            & (
                error_brazo_carry
                < 0.10
            )

        )


        self._macro_estado = torch.where(

            brazo_carry_listo,

            4,

            self._macro_estado,

        )


        just_entered_nav_shelf = (

            (
                previous_macro_estado
                == 3
            )

            & (
                self._macro_estado
                == 4
            )

        )


        if just_entered_nav_shelf.any():

            self._deposit_reference_xy[
                just_entered_nav_shelf
            ] = robot_pos[
                just_entered_nav_shelf
            ]


        recien_llegados_estante = (

            (
                self._macro_estado
                == 4
            )

            & (
                distancia_marcador
                < 0.05
            )

        )


        self._macro_estado = torch.where(

            recien_llegados_estante,

            5,

            self._macro_estado,

        )


        brazo_p3_listo = (

            (
                self._macro_estado
                == 5
            )

            & (
                error_brazo_p3
                < 0.10
            )

        )


        self._macro_estado = torch.where(

            brazo_p3_listo,

            6,

            self._macro_estado,

        )


        nav_mask = (
            self._macro_estado
            == 0
        )


        transition_mask = (
            self._macro_estado
            == 1
        )


        pickup_mask = (
            self._macro_estado
            == 2
        )


        carry_trans_mask = (
            self._macro_estado
            == 3
        )


        nav_shelf_mask = (
            self._macro_estado
            == 4
        )


        p3_trans_mask = (
            self._macro_estado
            == 5
        )


        deposit_mask = (
            self._macro_estado
            == 6
        )


        self._time_in_pickup = torch.where(

            pickup_mask,

            self._time_in_pickup + 1,

            torch.zeros_like(
                self._time_in_pickup
            ),

        )


        comandos_base = torch.zeros(
            self._N,
            4,
            device=self.device,
        )


        mask_nav = (
            nav_mask
            | nav_shelf_mask
        )


        if mask_nav.any():

            progreso = torch.clamp(

                (
                    distancia_target[
                        mask_nav
                    ]
                    - 0.50
                )
                / (
                    1.5
                    - 0.50
                ),

                0.0,
                1.0,

            )


            target_angle = torch.where(

                nav_shelf_mask[
                    mask_nav
                ],

                torch.zeros_like(
                    progreso
                ),

                (
                    1.0
                    - progreso
                )
                * (
                    math.pi
                    / 2
                ),

            )


            error_w = (

                angulo_relativo[
                    mask_nav
                ]

                - target_angle

            )


            error_w = torch.atan2(

                torch.sin(
                    error_w
                ),

                torch.cos(
                    error_w
                ),

            )


            vx_target = torch.clamp(

                distancia_target[
                    mask_nav
                ]
                - 0.48,

                0.0,
                0.8,

            )


            desalineado = (

                torch.abs(
                    error_w
                )
                > 0.3

            )


            vx_target = torch.where(

                desalineado,

                torch.clamp(
                    vx_target,
                    max=0.15,
                ),

                vx_target,

            )


            emergencia = (

                min_dist_otro_agente[
                    mask_nav
                ]

                < self.cfg.avoidance_emergency_radius

            )


            vx_target = torch.where(

                emergencia,

                torch.zeros_like(
                    vx_target
                ),

                vx_target,

            )


            comandos_base[
                mask_nav,
                0
            ] = vx_target


            comandos_base[
                mask_nav,
                2
            ] = torch.clamp(

                error_w * 1.5,

                -0.8,
                0.8,

            )


        stationary_mask = ~mask_nav


        comandos_base[
            stationary_mask,
            0
        ] = 0.0


        comandos_base[
            stationary_mask,
            1
        ] = 0.0


        comandos_base[
            stationary_mask,
            2
        ] = 0.0


        comandos_base[
            :,
            3
        ] = 1.0


        acciones_brazo = torch.zeros(
            self._N,
            6,
            device=self.device,
        )


        acciones_gripper = torch.full(
            (
                self._N,
                1,
            ),
            -1.0,
            device=self.device,
        )


        if pickup_mask.any():

            obs_p2 = (
                self._obtener_obs_p2()
            )


            with torch.no_grad():

                acc_p2 = torch.clamp(

                    self.p2(
                        obs_p2.float()
                    ),

                    -1.0,
                    1.0,

                )


            acciones_brazo[
                pickup_mask
            ] = acc_p2[
                pickup_mask,
                0:6,
            ]


            acciones_gripper[
                pickup_mask
            ] = acc_p2[
                pickup_mask,
                6,
            ].unsqueeze(1)


        if deposit_mask.any():

            obs_p3 = (
                self._obtener_obs_p3()
            )


            with torch.no_grad():

                acc_p3 = torch.clamp(

                    self.p3(
                        obs_p3.float()
                    ),

                    -1.0,
                    1.0,

                )


            acciones_brazo[
                deposit_mask
            ] = acc_p3[
                deposit_mask,
                0:6,
            ]


            acciones_gripper[
                deposit_mask
            ] = acc_p3[
                deposit_mask,
                6,
            ].unsqueeze(1)


        obs_p1 = self._obtener_obs_p1(
            comandos_base
        )


        with torch.no_grad():

            acciones_p1 = self.p1(
                obs_p1.float()
            )


        acciones_p1 = torch.nan_to_num(

            acciones_p1,

            nan=0.0,

            posinf=0.0,

            neginf=0.0,

        )


        self._previous_low_level_actions = (
            acciones_p1.clone()
        )


        self._processed_actions = (
            self._s_default_joint_pos.clone()
        )


        leg_targets = (

            self._s_default_joint_pos[
                :,
                self._leg_joint_indices,
            ]

            + self.cfg.action_scale
            * acciones_p1

        )


        mask_congelar_patas = (
            deposit_mask
        )


        leg_targets = torch.where(

            mask_congelar_patas.unsqueeze(
                1
            ).expand_as(
                leg_targets
            ),

            self._frozen_leg_pos,

            leg_targets,

        )


        self._processed_actions[
            :,
            self._leg_joint_indices,
        ] = leg_targets


        raw_arm_target = torch.zeros(
            self._N,
            6,
            device=self.device,
        )


        if nav_mask.any():

            raw_arm_target[
                nav_mask
            ] = (
                self.p1_arm_defaults
            )


        if transition_mask.any():

            raw_arm_target[
                transition_mask
            ] = (
                self.p2_arm_defaults
            )


        if pickup_mask.any():

            raw_arm_target[
                pickup_mask
            ] = (

                self.p2_arm_defaults

                + acciones_brazo[
                    pickup_mask
                ]
                * 6.28318

            )


        if carry_trans_mask.any():

            raw_arm_target[
                carry_trans_mask
            ] = (
                self.p_carry_defaults
            )


        if nav_shelf_mask.any():

            raw_arm_target[
                nav_shelf_mask
            ] = (
                self.p_carry_defaults
            )


        if p3_trans_mask.any():

            raw_arm_target[
                p3_trans_mask
            ] = (
                self.p3_arm_defaults
            )


        if deposit_mask.any():

            raw_arm_target[
                deposit_mask
            ] = (

                self.p3_arm_defaults

                + acciones_brazo[
                    deposit_mask
                ]
                * 3.14

            )


        max_step = torch.full(
            (
                self._N,
                1,
            ),
            10.0,
            device=self.device,
        )


        max_step[
            transition_mask
        ] = 0.04


        max_step[
            carry_trans_mask
            | p3_trans_mask
        ] = 0.015


        diff = (
            raw_arm_target
            - self._smoothed_arm_target
        )


        self._smoothed_arm_target += (
            torch.clamp(
                diff,
                -max_step,
                max_step,
            )
        )


        mask_transicion_fuerte = (

            transition_mask

            | carry_trans_mask

            | p3_trans_mask

        )


        cerca_del_final = (
            torch.norm(
                diff,
                dim=1,
            )
            < 0.05
        )


        mask_integrar = (

            mask_transicion_fuerte

            & cerca_del_final

        )


        ki = 0.02


        target_fijo = torch.zeros_like(
            arm_pos_fisico
        )


        target_fijo = torch.where(

            transition_mask.unsqueeze(1),

            self.p2_arm_defaults,

            target_fijo,

        )


        target_fijo = torch.where(

            carry_trans_mask.unsqueeze(1),

            self.p_carry_defaults,

            target_fijo,

        )


        target_fijo = torch.where(

            p3_trans_mask.unsqueeze(1),

            self.p3_arm_defaults,

            target_fijo,

        )


        error_real = (
            target_fijo
            - arm_pos_fisico
        )


        self._arm_integral_error[
            mask_integrar
        ] += (

            error_real[
                mask_integrar
            ]
            * ki

        )


        self._arm_integral_error = (
            torch.clamp(
                self._arm_integral_error,
                -0.15,
                0.15,
            )
        )


        self._arm_integral_error[
            ~mask_transicion_fuerte
        ] = 0.0


        self._processed_actions[
            :,
            self._arm_joint_indices,
        ] = (

            self._smoothed_arm_target

            + self._arm_integral_error

        )


        mask_asegurar_caja = (

            carry_trans_mask

            | nav_shelf_mask

            | p3_trans_mask

        )


        acciones_gripper = torch.where(

            mask_asegurar_caja.unsqueeze(1),

            torch.ones(
                1,
                device=self.device,
            ),

            acciones_gripper,

        )


        gripper_target = (

            (
                acciones_gripper
                + 1.0
            )

            / 2.0

            * 1.2

        )


        self._processed_actions[
            :,
            self._gripper_joint_indices,
        ] = (

            gripper_target.expand(

                -1,

                len(
                    self._gripper_joint_indices
                )

            )

        )


        for i in range(
            self.num_robots
        ):

            idx = (
                self._flat_idx_by_agent[i]
            )


            self._robots[
                i
            ].set_joint_position_target(

                self._processed_actions[
                    idx
                ]

            )


        just_entered_deposit = (

            (
                previous_macro_estado
                == 5
            )

            & (
                self._macro_estado
                == 6
            )

        )


        if just_entered_deposit.any():

            self._frozen_leg_pos[
                just_entered_deposit
            ] = self._s_joint_pos[
                just_entered_deposit,
                self._leg_joint_indices,
            ]


        self._check_and_apply_soft_resets()


    def _apply_action(
        self
    ):

        pass


    def _obtener_obs_p1(
        self,
        velocity_commands: torch.Tensor,
    ):

        joint_pos = (

            self._s_joint_pos[
                :,
                self._leg_joint_indices,
            ]

            - self._s_default_joint_pos[
                :,
                self._leg_joint_indices,
            ]

        )


        joint_vel = self._s_joint_vel[
            :,
            self._leg_joint_indices,
        ]


        arm_rel = (

            self._s_joint_pos[
                :,
                self._arm_joint_indices,
            ]

            - self._s_default_joint_pos[
                :,
                self._arm_joint_indices,
            ]

        )


        obs = torch.cat(

            [

                self._s_root_lin_vel_b,

                self._s_root_ang_vel_b,

                self._s_projected_gravity_b,

                velocity_commands,

                joint_pos,

                joint_vel,

                self._previous_low_level_actions,

                arm_rel,

            ],

            dim=-1,

        ).to(
            torch.float32
        )


        if self._p1_obs_mean is not None:

            obs = (

                obs
                - self._p1_obs_mean

            ) / torch.clamp(

                self._p1_obs_std,

                min=1e-8,

            )


        return obs


    def _obtener_obs_p2(
        self
    ):

        robot_pos = self._s_root_pos

        robot_yaw = self._s_root_yaw

        box_pos = self._s_box_pos3d

        ee_pos = self._s_ee_pos

        ee_quat = self._s_ee_quat


        cos_y = torch.cos(
            robot_yaw
        )


        sin_y = torch.sin(
            robot_yaw
        )


        def to_local_frame(
            target_pos,
            origin_pos,
            c,
            s,
        ):

            dx = (

                target_pos[
                    :,
                    0
                ]

                - origin_pos[
                    :,
                    0
                ]

            )


            dy = (

                target_pos[
                    :,
                    1
                ]

                - origin_pos[
                    :,
                    1
                ]

            )


            dz = (

                target_pos[
                    :,
                    2
                ]

                - origin_pos[
                    :,
                    2
                ]

            )


            loc_x = (
                dx * c
                + dy * s
            )


            loc_y = (
                -dx * s
                + dy * c
            )


            return torch.stack(

                [

                    loc_x,

                    loc_y,

                    dz,

                ],

                dim=1,

            )


        box_pos_local = (
            to_local_frame(
                box_pos,
                robot_pos,
                cos_y,
                sin_y,
            )
        )


        ee_pos_local = (
            to_local_frame(
                ee_pos,
                robot_pos,
                cos_y,
                sin_y,
            )
        )


        rel_box_local_2d = (
            box_pos_local[
                :,
                :2
            ]
        )


        distance = torch.norm(

            rel_box_local_2d,

            dim=1,

            keepdim=True,

        )


        rel_box_normalized_local = (

            rel_box_local_2d

            / torch.clamp(

                distance,

                min=0.1,

            )

        )


        angle_to_box_local = (
            torch.atan2(
                box_pos_local[
                    :,
                    1
                ],
                box_pos_local[
                    :,
                    0
                ],
            ).unsqueeze(-1)
        )


        ee_to_box_local = (
            box_pos_local
            - ee_pos_local
        )


        robot_quat_inv = torch.stack(

            [

                torch.cos(
                    robot_yaw / 2
                ),

                torch.zeros_like(
                    robot_yaw
                ),

                torch.zeros_like(
                    robot_yaw
                ),

                -torch.sin(
                    robot_yaw / 2
                ),

            ],

            dim=1,

        )


        ee_quat_local = tf.quat_mul(

            robot_quat_inv,

            ee_quat,

        )


        ee_rot_vec_local = (
            tf.axis_angle_from_quat(
                ee_quat_local
            )
        )


        arm_pos = self._s_joint_pos[
            :,
            self._arm_joint_indices,
        ]


        arm_pos_normalized = (

            arm_pos

            - self.p2_arm_defaults

        ) / 3.14


        box_height = box_pos[
            :,
            2
        ]


        box_top = (
            box_height
            + 0.05
        )


        palm_offset = torch.tensor(

            [
                0.0,
                0.0,
                -0.10,
            ],

            device=self.device,

        ).repeat(

            self._N,

            1,

        )


        palm_pos_world = (

            ee_pos

            + tf.quat_apply(

                ee_quat,

                palm_offset,

            )

        )


        height_above_box = (

            palm_pos_world[
                :,
                2
            ]

            - box_top

        )


        is_above_box = (

            height_above_box

            > self.cfg.min_height_above_box

        )


        palm_normal = tf.quat_apply(

            ee_quat,

            torch.tensor(

                [
                    0.0,
                    0.0,
                    -1.0,
                ],

                device=self.device,

            ).repeat(

                self._N,

                1,

            ),

        )


        world_down = torch.tensor(

            [
                0.0,
                0.0,
                -1.0,
            ],

            device=self.device,

        ).repeat(

            self._N,

            1,

        )


        orientation_alignment = torch.clamp(

            torch.sum(

                palm_normal
                * world_down,

                dim=1,

            ),

            0.0,

            1.0,

        )


        target_grasp_point = (
            box_pos.clone()
        )


        target_grasp_point[
            :,
            2
        ] = box_top


        palm_to_target_dist_xy = (
            torch.norm(

                palm_pos_world[
                    :,
                    :2
                ]

                - target_grasp_point[
                    :,
                    :2
                ],

                dim=1,

            )
        )


        palm_to_target_dist_z = torch.abs(

            palm_pos_world[
                :,
                2
            ]

            - target_grasp_point[
                :,
                2
            ]

        )


        gripper_pos = self._s_joint_pos[
            :,
            self._gripper_joint_indices,
        ]


        is_gripper_closed = (

            gripper_pos.mean(
                dim=1
            )

            > 0.25

        )


        is_well_positioned = (

            (
                palm_to_target_dist_xy
                < 0.05
            )

            & (
                palm_to_target_dist_z
                < 0.08
            )

        )


        is_at_contact_point = (

            is_well_positioned

            & is_gripper_closed

        )


        self._p2_contact_frames = torch.where(

            is_at_contact_point,

            self._p2_contact_frames + 1,

            torch.zeros_like(
                self._p2_contact_frames
            ),

        )


        is_holding = (
            self._p2_contact_frames
            >= 10
        )


        phase_1_complete = (

            (
                orientation_alignment
                > 0.85
            )

            & (

                (
                    palm_to_target_dist_xy
                    < self.cfg.phase1_xy_threshold
                )

                | is_holding

            )

            & is_above_box

        )


        phase_2_complete = (

            is_holding

            & phase_1_complete

        )


        p2_task_phase = torch.ones(

            self._N,

            dtype=torch.long,

            device=self.device,

        )


        p2_task_phase = torch.where(

            phase_1_complete,

            torch.tensor(
                2,
                device=self.device,
            ),

            p2_task_phase,

        )


        p2_task_phase = torch.where(

            phase_2_complete,

            torch.tensor(
                3,
                device=self.device,
            ),

            p2_task_phase,

        )


        phase_one_hot = torch.zeros(

            self._N,

            4,

            device=self.device,

        )


        phase_one_hot[

            torch.arange(
                self._N,
                device=self.device,
            ),

            p2_task_phase

        ] = 1.0


        time_phase = (

            self._time_in_pickup

            / self.max_episode_length

        ).unsqueeze(-1)


        fake_yaw = torch.zeros_like(
            robot_yaw
        ).unsqueeze(-1)


        fake_cos = torch.ones_like(
            robot_yaw
        ).unsqueeze(-1)


        fake_sin = torch.zeros_like(
            robot_yaw
        ).unsqueeze(-1)


        obs = torch.cat(

            [

                rel_box_normalized_local,

                (
                    box_height
                    - 0.05
                ).unsqueeze(-1),

                distance,

                angle_to_box_local,

                fake_yaw,

                fake_cos,

                fake_sin,

                arm_pos_normalized,

                ee_pos_local,

                ee_to_box_local,

                ee_rot_vec_local,

                phase_one_hot,

                time_phase,

            ],

            dim=-1,

        ).to(
            torch.float32
        )


        if self._p2_obs_mean is not None:

            obs = (

                obs
                - self._p2_obs_mean

            ) / torch.clamp(

                self._p2_obs_std,

                min=1e-8,

            )


        return obs


    def _obtener_obs_p3(
        self
    ):

        arm_pos = self._s_joint_pos[
            :,
            self._arm_joint_indices,
        ]


        arm_vel = self._s_joint_vel[
            :,
            self._arm_joint_indices,
        ]


        gripper_pos = self._s_joint_pos[
            :,
            self._gripper_joint_indices[0],
        ].unsqueeze(1)


        anchor_xy = (
            self._deposit_reference_xy
        )


        anchor_z = (
            self._terrain.env_origins[
                self._env_idx_flat,
                2,
            ]
        )


        yaw = self._s_root_yaw


        cos_y = torch.cos(
            yaw
        )


        sin_y = torch.sin(
            yaw
        )


        def to_local(
            pos_world
        ):

            dx = (

                pos_world[
                    :,
                    0
                ]

                - anchor_xy[
                    :,
                    0
                ]

            )


            dy = (

                pos_world[
                    :,
                    1
                ]

                - anchor_xy[
                    :,
                    1
                ]

            )


            dz = (

                pos_world[
                    :,
                    2
                ]

                - anchor_z

            )


            loc_x = (

                dx
                * cos_y

                + dy
                * sin_y

            )


            loc_y = (

                -dx
                * sin_y

                + dy
                * cos_y

            )


            return torch.stack(

                [

                    loc_x,

                    loc_y,

                    dz,

                ],

                dim=1,

            )


        caja_pos_local = to_local(

            self._s_box_pos3d

        )


        target_pos_local = to_local(

            self._s_marcador_deposito_pos3d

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

                vector_distancia,

            ],

            dim=-1,

        ).float()


        if self._p3_obs_mean is not None:

            obs = (

                obs
                - self._p3_obs_mean

            ) / torch.clamp(

                self._p3_obs_std,

                min=1e-8,

            )


        return torch.nan_to_num(

            obs,

            nan=0.0,

            posinf=0.0,

            neginf=0.0,

        )


    def _get_observations(
        self
    ) -> dict:

        return {

            "policy": torch.zeros(

                self.num_envs,

                29,

                device=self.device,

            )

        }


    def _get_rewards(
        self
    ) -> torch.Tensor:

        return torch.zeros(

            self.num_envs,

            device=self.device,

        )


    def _get_dones(
        self
    ):

        time_out = (

            self.episode_length_buf
            >= self.max_episode_length - 1

        )


        died_per_env = torch.zeros(

            self.num_envs,

            dtype=torch.bool,

            device=self.device,

        )


        return (
            died_per_env,
            time_out,
        )


    def _reset_idx(
        self,
        env_ids: torch.Tensor | None,
    ):

        if (

            env_ids is None

            or len(env_ids)
            == self.num_envs

        ):

            env_ids = (
                self._robots[
                    0
                ]._ALL_INDICES
            )


        for robot in self._robots:

            robot.reset(
                env_ids
            )


        for caja in self._cajas:

            caja.reset(
                env_ids
            )


        super()._reset_idx(
            env_ids
        )


        flat_ids = (
            self._agent_flat_indices(
                env_ids
            )
        )


        self._macro_estado[
            flat_ids
        ] = 0


        self._time_in_pickup[
            flat_ids
        ] = 0.0


        default_joint_pos_stack = (
            self._stack_agents(
                [

                    robot.data.default_joint_pos

                    for robot in self._robots

                ]
            )
        )


        self._frozen_leg_pos[
            flat_ids
        ] = default_joint_pos_stack[
            flat_ids,
            self._leg_joint_indices,
        ]


        self.episode_length_buf[
            env_ids
        ] = 0


        self._previous_low_level_actions[
            flat_ids
        ] = 0.0


        self._smoothed_arm_target[
            flat_ids
        ] = self.p1_arm_defaults.clone()


        self._p2_contact_frames[
            flat_ids
        ] = 0


        self._arm_integral_error[
            flat_ids
        ] = 0.0


        self._deposit_reference_xy[
            flat_ids
        ] = 0.0


        if hasattr(
            self,
            "_cajas_despachadas",
        ):

            self._cajas_despachadas[
                env_ids
            ] = self.num_robots


        env_origins = (
            self._terrain.env_origins[
                env_ids
            ]
        )


        for robot in self._robots:

            robot_state = (
                robot.data.default_root_state[
                    env_ids
                ].clone()
            )


            robot_state[
                :,
                0
            ] += env_origins[
                :,
                0
            ]


            robot_state[
                :,
                1
            ] += env_origins[
                :,
                1
            ]


            robot_state[
                :,
                2
            ] += env_origins[
                :,
                2
            ]


            robot.write_root_pose_to_sim(

                robot_state[
                    :,
                    :7
                ],

                env_ids,

            )


            robot.write_root_velocity_to_sim(

                robot_state[
                    :,
                    7:
                ],

                env_ids,

            )


            robot.write_joint_state_to_sim(

                robot.data.default_joint_pos[
                    env_ids
                ],

                robot.data.default_joint_vel[
                    env_ids
                ],

                None,

                env_ids,

            )


        for caja in self._cajas:

            caja_state = (
                caja.data.default_root_state[
                    env_ids
                ].clone()
            )


            caja_state[
                :,
                0
            ] += env_origins[
                :,
                0
            ]


            caja_state[
                :,
                1
            ] += env_origins[
                :,
                1
            ]


            caja_state[
                :,
                2
            ] += env_origins[
                :,
                2
            ]


            caja.write_root_pose_to_sim(

                caja_state[
                    :,
                    :7
                ],

                env_ids,

            )


            caja.write_root_velocity_to_sim(

                torch.zeros_like(

                    caja_state[
                        :,
                        7:
                    ]

                ),

                env_ids,

            )


        for i in range(
            self.num_robots
        ):

            marcador_state = (
                self._marcadores[
                    i
                ].data.default_root_state[
                    env_ids
                ].clone()
            )


            marcador_state[
                :,
                0
            ] += env_origins[
                :,
                0
            ]


            marcador_state[
                :,
                1
            ] += env_origins[
                :,
                1
            ]


            marcador_state[
                :,
                2
            ] += env_origins[
                :,
                2
            ]


            self._marcadores[
                i
            ].write_root_pose_to_sim(

                marcador_state[
                    :,
                    :7
                ],

                env_ids,

            )


            deposito_state = (
                self._marcadores_deposito[
                    i
                ].data.default_root_state[
                    env_ids
                ].clone()
            )


            deposito_state[
                :,
                0
            ] += env_origins[
                :,
                0
            ]


            deposito_state[
                :,
                1
            ] += env_origins[
                :,
                1
            ]


            deposito_state[
                :,
                2
            ] += env_origins[
                :,
                2
            ]


            self._marcadores_deposito[
                i
            ].write_root_pose_to_sim(

                deposito_state[
                    :,
                    :7
                ],

                env_ids,

            )


    def _check_and_apply_soft_resets(
        self
    ):

        limite = (
            self.cfg.cajas_totales_por_env
        )


        for i in range(
            self.num_robots
        ):

            idx = (
                self._flat_idx_by_agent[i]
            )


            robot = self._robots[i]

            caja = self._cajas[i]

            marcador_deposito = (
                self._marcadores_deposito[i]
            )

            contact_sensor = (
                self._contact_sensors[i]
            )


            caja_pos = caja.data.root_pos_w[
                :,
                :3
            ]


            target_pos = (
                marcador_deposito
                .data
                .root_pos_w[
                    :,
                    :3
                ]
            )


            gripper_pos = robot.data.joint_pos[
                :,
                self._gripper_joint_indices[0],
            ]


            macro_estado_agent = (
                self._macro_estado[idx]
            )


            dist_caja_estante = torch.norm(

                caja_pos
                - target_pos,

                dim=1,

            )


            gripper_abierto = (
                gripper_pos
                < 0.1
            )


            termino_deposito = (

                (
                    dist_caja_estante
                    <= 0.05
                )

                & gripper_abierto

                & (
                    macro_estado_agent
                    == 6
                )

            )


            net_contact_forces = (

                contact_sensor
                .data
                .net_forces_w_history

            )


            base_id, _ = (
                contact_sensor.find_bodies(
                    "base"
                )
            )


            contacto_fuerte = torch.any(

                torch.max(

                    torch.norm(

                        net_contact_forces[
                            :,
                            :,
                            base_id,
                        ],

                        dim=-1,

                    ),

                    dim=1,

                )[0]

                > 1.0,

                dim=1,

            )


            mask_fase_locomocion = (

                (
                    macro_estado_agent
                    == 0
                )

                |

                (
                    macro_estado_agent
                    == 4
                )

            )


            is_fallen = (

                contacto_fuerte

                & mask_fase_locomocion

            )


            caja_en_piso = (

                caja_pos[
                    :,
                    2
                ]

                < 0.3

            )


            perdio_caja = (

                caja_en_piso

                & (
                    macro_estado_agent
                    > 2
                )

            )


            fallo = (

                is_fallen

                | perdio_caja

            )


            needs_reset = (

                termino_deposito

                | fallo

            )


            if not needs_reset.any():

                continue


            envs_reset = (

                needs_reset
                .nonzero(
                    as_tuple=False
                )
                .flatten()

            )


            flat_reset = idx[
                envs_reset
            ]


            self._macro_estado[
                flat_reset
            ] = 0


            self._time_in_pickup[
                flat_reset
            ] = 0.0


            self._p2_contact_frames[
                flat_reset
            ] = 0


            self._smoothed_arm_target[
                flat_reset
            ] = (
                self.p1_arm_defaults.clone()
            )


            self._previous_low_level_actions[
                flat_reset
            ] = 0.0


            self._arm_integral_error[
                flat_reset
            ] = 0.0


            if limite < 0:

                puede_seguir = (
                    torch.ones_like(
                        envs_reset,
                        dtype=torch.bool,
                    )
                )

            else:

                puede_seguir = (

                    self._cajas_despachadas[
                        envs_reset
                    ]

                    < limite

                )


            envs_con_trabajo = (
                envs_reset[
                    puede_seguir
                ]
            )


            envs_sin_trabajo = (
                envs_reset[
                    ~puede_seguir
                ]
            )


            if len(
                envs_sin_trabajo
            ) > 0:

                flat_sin_trabajo = idx[
                    envs_sin_trabajo
                ]


                self._macro_estado[
                    flat_sin_trabajo
                ] = 7


            if len(
                envs_con_trabajo
            ) == 0:

                continue


            if limite >= 0:

                self._cajas_despachadas[
                    envs_con_trabajo
                ] += 1


            env_origins = (
                self._terrain.env_origins[
                    envs_con_trabajo
                ]
            )


            fallo_con_trabajo = (
                fallo[
                    envs_con_trabajo
                ]
            )


            envs_fallo_local = (

                fallo_con_trabajo
                .nonzero(
                    as_tuple=False
                )
                .flatten()

            )


            if len(
                envs_fallo_local
            ) > 0:

                envs_fallo_global = (
                    envs_con_trabajo[
                        envs_fallo_local
                    ]
                )


                robot_state = (
                    robot.data.default_root_state[
                        envs_fallo_global
                    ].clone()
                )


                robot_state[
                    :,
                    0
                ] += (
                    self._terrain
                    .env_origins[
                        envs_fallo_global,
                        0,
                    ]
                )


                robot_state[
                    :,
                    1
                ] += (
                    self._terrain
                    .env_origins[
                        envs_fallo_global,
                        1,
                    ]
                )


                robot_state[
                    :,
                    2
                ] += (
                    self._terrain
                    .env_origins[
                        envs_fallo_global,
                        2,
                    ]
                )


                robot.write_root_pose_to_sim(

                    robot_state[
                        :,
                        :7
                    ],

                    envs_fallo_global,

                )


                robot.write_root_velocity_to_sim(

                    torch.zeros_like(
                        robot_state[
                            :,
                            7:
                        ]
                    ),

                    envs_fallo_global,

                )


                robot.write_joint_state_to_sim(

                    robot.data.default_joint_pos[
                        envs_fallo_global
                    ],

                    robot.data.default_joint_vel[
                        envs_fallo_global
                    ],

                    None,

                    envs_fallo_global,

                )


            caja_state = (
                caja.data.default_root_state[
                    envs_con_trabajo
                ].clone()
            )


            caja_state[
                :,
                0
            ] += env_origins[
                :,
                0
            ]


            caja_state[
                :,
                1
            ] += env_origins[
                :,
                1
            ]


            caja_state[
                :,
                2
            ] += env_origins[
                :,
                2
            ]


            caja.write_root_pose_to_sim(

                caja_state[
                    :,
                    :7
                ],

                envs_con_trabajo,

            )


            caja.write_root_velocity_to_sim(

                torch.zeros_like(

                    caja_state[
                        :,
                        7:
                    ]

                ),

                envs_con_trabajo,

            )


            marcador = (
                self._marcadores[i]
            )


            marcador_state = (
                marcador
                .data
                .default_root_state[
                    envs_con_trabajo
                ]
                .clone()
            )


            marcador_state[
                :,
                0
            ] += env_origins[
                :,
                0
            ]


            marcador_state[
                :,
                1
            ] += env_origins[
                :,
                1
            ]


            marcador_state[
                :,
                2
            ] += env_origins[
                :,
                2
            ]


            marcador.write_root_pose_to_sim(

                marcador_state[
                    :,
                    :7
                ],

                envs_con_trabajo,

            )


            deposito_state = (

                marcador_deposito
                .data
                .default_root_state[
                    envs_con_trabajo
                ]
                .clone()

            )


            deposito_state[
                :,
                0
            ] += env_origins[
                :,
                0
            ]


            deposito_state[
                :,
                1
            ] += env_origins[
                :,
                1
            ]


            deposito_state[
                :,
                2
            ] += env_origins[
                :,
                2
            ]


            marcador_deposito.write_root_pose_to_sim(

                deposito_state[
                    :,
                    :7
                ],

                envs_con_trabajo,

            )


    def _stack_agents(
        self,
        tensors_per_agent: list[torch.Tensor],
    ) -> torch.Tensor:

        stacked = torch.stack(

            tensors_per_agent,

            dim=1,

        )


        return stacked.reshape(

            self._N,

            *stacked.shape[
                2:
            ],

        )


    def _agent_flat_indices(
        self,
        env_ids: torch.Tensor,
    ) -> torch.Tensor:

        offsets = torch.arange(

            self.num_robots,

            device=self.device,

        )


        return (

            env_ids.unsqueeze(1)

            * self.num_robots

            + offsets.unsqueeze(0)

        ).flatten()


    def _compute_repulsion(
        self,
        pos_xy_flat: torch.Tensor,
        yaw_flat: torch.Tensor,
    ):

        E = self.num_envs

        A = self.num_robots


        pos = pos_xy_flat.view(

            E,

            A,

            2,

        )


        yaw = yaw_flat.view(

            E,

            A,

        )


        repulsion = torch.zeros(

            (
                E,
                A,
                2,
            ),

            device=self.device,

        )


        min_dist = torch.full(

            (
                E,
                A,
            ),

            1e6,

            device=self.device,

        )


        dir_all = torch.stack(

            [

                torch.cos(
                    yaw
                ),

                torch.sin(
                    yaw
                ),

            ],

            dim=-1,

        )


        for i in range(
            1,
            A
        ):

            for j in range(
                i
            ):

                pos_i = pos[
                    :,
                    i,
                    :
                ]


                pos_j = pos[
                    :,
                    j,
                    :
                ]


                diff_i_to_j = (
                    pos_j
                    - pos_i
                )


                dist = torch.norm(

                    diff_i_to_j,

                    dim=1,

                )


                min_dist[
                    :,
                    i
                ] = torch.minimum(

                    min_dist[
                        :,
                        i
                    ],

                    dist,

                )


                min_dist[
                    :,
                    j
                ] = torch.minimum(

                    min_dist[
                        :,
                        j
                    ],

                    dist,

                )


                mask_cerca = (

                    dist

                    < self.cfg.avoidance_radius

                )


                if not mask_cerca.any():

                    continue


                dir_i_to_j = (

                    diff_i_to_j

                    / torch.clamp(

                        dist.unsqueeze(-1),

                        min=1e-4,

                    )

                )


                dir_j = dir_all[
                    :,
                    j,
                    :
                ]


                t1 = torch.stack(

                    [

                        dir_i_to_j[
                            :,
                            1
                        ],

                        -dir_i_to_j[
                            :,
                            0
                        ],

                    ],

                    dim=1,

                )


                t2 = torch.stack(

                    [

                        -dir_i_to_j[
                            :,
                            1
                        ],

                        dir_i_to_j[
                            :,
                            0
                        ],

                    ],

                    dim=1,

                )


                dot_t1 = (

                    t1
                    * dir_j

                ).sum(

                    dim=1,

                    keepdim=True,

                )


                vector_tangencial = torch.where(

                    dot_t1 < 0,

                    t1,

                    t2,

                )


                fuerza_evasion = (

                    -dir_i_to_j
                    * 0.2

                    + vector_tangencial
                    * 2.5

                )


                intensidad = (

                    self.cfg.avoidance_radius
                    - dist

                ) / self.cfg.avoidance_radius


                intensidad = torch.clamp(

                    intensidad,

                    0.0,

                    1.0,

                ).unsqueeze(-1)


                repulsion_ij = (

                    fuerza_evasion
                    * intensidad
                    * self.cfg.avoidance_gain

                )


                repulsion[
                    mask_cerca,
                    i,
                    :
                ] += (

                    repulsion_ij[
                        mask_cerca
                    ]

                )


                repulsion[
                    mask_cerca,
                    j,
                    :
                ] -= (

                    repulsion_ij[
                        mask_cerca
                    ]

                )


        max_repulsion_mag = 1.8


        rep_norm = torch.norm(

            repulsion,

            dim=-1,

            keepdim=True,

        ).clamp(

            min=1e-6

        )


        scale = torch.clamp(

            max_repulsion_mag
            / rep_norm,

            max=1.0,

        )


        repulsion = (

            repulsion
            * scale

        )


        return (

            repulsion.reshape(
                self._N,
                2,
            ),

            min_dist.reshape(
                self._N
            ),

        )
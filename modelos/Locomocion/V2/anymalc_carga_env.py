from __future__ import annotations

import math

import gymnasium as gym
import torch

import isaaclab.sim as sim_utils

from isaaclab.assets import Articulation, RigidObject
from isaaclab.envs import DirectRLEnv
from isaaclab.sensors import ContactSensor

from .anymalc_carga_env_cfg import AnymalConCargaEnvCfg

from .joint_mapping import (
    get_leg_joint_indices,
    get_arm_joint_indices,
    get_gripper_joint_indices,
)

class AnymalConCargaEnv(DirectRLEnv):

    cfg: AnymalConCargaEnvCfg

    def __init__(
        self,
        cfg: AnymalConCargaEnvCfg,
        render_mode: str | None = None,
        **kwargs,
    ):

        super().__init__(
            cfg,
            render_mode,
            **kwargs,
        )        

        self._actions = torch.zeros(
            self.num_envs,
            gym.spaces.flatdim(
                self.single_action_space
            ),
            device=self.device,
        )

        self._previous_actions = torch.zeros_like(
            self._actions
        )

                                   
        self._commands = torch.zeros(
            self.num_envs,
            4,
            device=self.device,
        )

        self._command_counter = torch.zeros(
            self.num_envs,
            dtype=torch.int32,
            device=self.device,
        )

        self._step_count = 0
        self._episode_count = 0
        self._last_log_step = 0


        self._settling_counter = torch.zeros(
            self.num_envs,
            dtype=torch.int32,
            device=self.device,
        )

        self._settling_steps = max(
            1,
            int(
                self.cfg.settling_time_s
                / self.step_dt
            ),
        )

        self._leg_joint_indices = (
            get_leg_joint_indices(
                self._robot,
                self.device,
            )
        )

        self._arm_joint_indices = (
            get_arm_joint_indices(
                self._robot,
                self.device,
            )
        )

        self._gripper_joint_indices = (
            get_gripper_joint_indices(
                self._robot,
                self.device,
            )
        )

        self._base_id, _ = (
            self._contact_sensor.find_bodies("base")
        )

        self._undesired_contact_body_ids, _ = (
            self._contact_sensor.find_bodies(".*THIGH")
        )

        def find_foot_index(foot_name: str) -> int:

            ids, _ = (
                self._contact_sensor.find_bodies(
                    foot_name
                )
            )

            if len(ids) == 0:
                raise ValueError(
                    f"No se encontró el body "
                    f"de contacto '{foot_name}'"
                )

            return ids[0]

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

        self._feet_ids = torch.tensor(
            [
                self._lf_foot_idx,
                self._rf_foot_idx,
                self._lh_foot_idx,
                self._rh_foot_idx,
            ],
            dtype=torch.long,
            device=self.device,
        )


        self._end_effector_body_id = None

        for i, name in enumerate(
            self._robot.body_names
        ):

            if (
                "j2n6s300_link_6"
                in name.lower()
            ):
                self._end_effector_body_id = i
                break

        if self._end_effector_body_id is None:
            raise RuntimeError(
                "No se encontró "
                "'j2n6s300_link_6' "
                "como end-effector."
            )

                                                                
                    
                                                                

        self._carry_nominal = torch.tensor(
            self.cfg.carry_arm_pose,
            dtype=torch.float32,
            device=self.device,
        )

        self._carry_target = torch.zeros(
            self.num_envs,
            len(self._arm_joint_indices),
            device=self.device,
        )

                                                                
                       
                                                                

        self._payload_mass = torch.zeros(
            self.num_envs,
            device=self.device,
        )

                                                                
              
                                                                

        self._episode_sums = {
            key: torch.zeros(
                self.num_envs,
                dtype=torch.float,
                device=self.device,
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

                                                                
           
                                                                

    def _setup_scene(self):

                                                                    
               
                                                                    

        self._robot = Articulation(
            self.cfg.robot
        )

        self.scene.articulations[
            "robot"
        ] = self._robot

                                                                    
                 
                                                                    

        self._payload = RigidObject(
            self.cfg.payload
        )

        self.scene.rigid_objects[
            "payload"
        ] = self._payload

                                                                    
                        
                                                                    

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

                                                                    
                     
                                                                    

        self._create_payload_fixed_joints()

                                                                    
                    
                                                                    

        if self.device == "cpu":

            self.scene.filter_collisions(
                global_prim_paths=[
                    self.cfg.terrain.prim_path
                ]
            )

                                                                    
             
                                                                    

        light_cfg = (
            sim_utils.DomeLightCfg(
                intensity=2000.0,
                color=(0.75, 0.75, 0.75),
            )
        )

        light_cfg.func(
            "/World/Light",
            light_cfg,
        )

                                                                
                       
                                                                

    def _create_payload_fixed_joints(self):

           

        try:

            import omni.usd
            from pxr import Gf, UsdPhysics

        except ImportError as exc:

            raise RuntimeError(
                "No se pudieron importar las APIs USD/Physics "
                "necesarias para crear el FixedJoint."
            ) from exc

        stage = (
            omni.usd
            .get_context()
            .get_stage()
        )

        if stage is None:

            raise RuntimeError(
                "No se pudo obtener el stage USD."
            )

                                                                
                               
                                                                

        attachment_offset = Gf.Vec3f(
            float(
                self.cfg.payload_attachment_offset[0]
            ),
            float(
                self.cfg.payload_attachment_offset[1]
            ),
            float(
                self.cfg.payload_attachment_offset[2]
            ),
        )

        identity_quat = Gf.Quatf(
            1.0,
            0.0,
            0.0,
            0.0,
        )

                                                                
                                    
                                                                

        for env_id in range(
            self.num_envs
        ):

            env_path = (
                f"/World/envs/env_{env_id}"
            )

            robot_path = (
                f"{env_path}/Robot"
            )

            payload_path = (
                f"{env_path}/Payload"
            )

            robot_prim = (
                stage.GetPrimAtPath(
                    robot_path
                )
            )

            payload_prim = (
                stage.GetPrimAtPath(
                    payload_path
                )
            )

            if not robot_prim.IsValid():

                raise RuntimeError(
                    f"No se encontró Robot "
                    f"en {robot_path}"
                )

            if not payload_prim.IsValid():

                raise RuntimeError(
                    f"No se encontró Payload "
                    f"en {payload_path}"
                )

                                                                
                           
                                                                

            end_effector_prim = (
                self._find_rigid_body_by_name(
                    robot_prim,
                    "j2n6s300_link_6",
                )
            )

            if end_effector_prim is None:

                raise RuntimeError(
                    "No se encontró el rigid body "
                    f"'j2n6s300_link_6' dentro de "
                    f"{robot_path}"
                )

                                                                
                        
                                                                

            joint_path = (
                f"{env_path}/PayloadFixedJoint"
            )

            fixed_joint = (
                UsdPhysics.FixedJoint.Define(
                    stage,
                    joint_path,
                )
            )

                                                                
                                   
                              
                                                                

            fixed_joint.GetBody0Rel().SetTargets(
                [end_effector_prim.GetPath()]
            )

            fixed_joint.GetBody1Rel().SetTargets(
                [payload_prim.GetPath()]
            )

                                                                
                                              
             
                                                          
                                                                

            fixed_joint.CreateLocalPos0Attr().Set(
                attachment_offset
            )

            fixed_joint.CreateLocalRot0Attr().Set(
                identity_quat
            )

                                                                
                                                
             
                                                         
                                                                

            fixed_joint.CreateLocalPos1Attr().Set(
                Gf.Vec3f(0.0, 0.0, 0.0)
            )

            fixed_joint.CreateLocalRot1Attr().Set(
                identity_quat
            )

        print(
            f"[CARGA] FixedJoint creado para "
            f"{self.num_envs} entornos."
        )

                                                                
                       
                                                                

    def _find_rigid_body_by_name(
        self,
        root_prim,
        body_name: str,
    ):


        from pxr import UsdPhysics

        stack = [
            root_prim
        ]

        while stack:

            prim = stack.pop()

            if (
                prim.GetName()
                == body_name
                and prim.HasAPI(
                    UsdPhysics.RigidBodyAPI
                )
            ):
                return prim

            children = prim.GetChildren()

            for child in children:
                stack.append(child)

        return None

                                                                
               
                                                                

    def _pre_physics_step(
        self,
        actions: torch.Tensor,
    ):

                                                                    
                                    
                                                                    

        self._actions = actions.clone()

                                                                    
                               
                                                                    
         
                                               
         
                                                 
                                               
         
                  
         
                                       
                                   
                                                                    

        settling = (
            self._settling_counter
            < self._settling_steps
        )

                                                     
                                
        self._settling_counter += (
            settling.int()
        )

                                                    
                       
        newly_active = (
            settling
            &
            (
                self._settling_counter
                >= self._settling_steps
            )
        )

        active = (
            self._settling_counter
            >= self._settling_steps
        )

                                                                    
                                                
                                                                    

        if torch.any(newly_active):

            self._resample_commands(
                newly_active
            )

            self._command_counter[
                newly_active
            ] = 0

                                                                    
                                          
                                                                    

        if torch.any(active):

            self._command_counter[
                active
            ] += 1

            change_mask = (
                active
                &
                (
                    self._command_counter
                    >= self.cfg.command_change_interval
                )
            )

            if torch.any(change_mask):

                self._resample_commands(
                    change_mask
                )

                self._command_counter[
                    change_mask
                ] = 0

                                                                    
                                
                                                                    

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

                                                                    
                  
                                                                    
         
                                        
         
                                                       
                     
                                                                    

        self._processed_actions[
            :,
            self._arm_joint_indices
        ] = self._carry_target

                                                                    
                    
                                                                    
         
                                                          
                                       
                                                                    

        if len(
            self._gripper_joint_indices
        ) > 0:

            self._processed_actions[
                :,
                self._gripper_joint_indices
            ] = 1.2

                                                                    
                             
                                                                    

        self._step_count += 1

                                                                
           
                                                                

    def _apply_action(self):

        self._robot.set_joint_position_target(
            self._processed_actions
        )

                                                                
                           
                                                                

    def _sample_carry_pose(
        self,
        env_ids: torch.Tensor,
    ):

        n = len(env_ids)

        pose = (
            self._carry_nominal
            .unsqueeze(0)
            .repeat(n, 1)
        )

        jitter = (
            torch.rand(
                n,
                len(self._arm_joint_indices),
                device=self.device,
            )
            - 0.5
        )

        jitter *= (
            2.0
            * self.cfg.carry_arm_jitter
        )

        pose += jitter

        self._carry_target[
            env_ids
        ] = pose

                                                                
                         
                                                                

    def _resample_commands(
        self,
        env_mask: torch.Tensor,
    ):

        n_envs_change = int(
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
            device=self.device,
        )

                                                                
                        
                                                                

        p1 = (
            self.cfg.standing_command_prob
        )

        p2 = (
            p1
            + self.cfg.forward_command_prob
        )

        p3 = (
            p2
            + self.cfg.gentle_turn_command_prob
        )

        p4 = (
            p3
            + self.cfg.hard_turn_command_prob
        )

        p5 = (
            p4
            + self.cfg.pivot_turn_command_prob
        )

        standing_mask = (
            rand < p1
        )

        forward_mask = (
            (rand >= p1)
            &
            (rand < p2)
        )

        gentle_turn_mask = (
            (rand >= p2)
            &
            (rand < p3)
        )

        hard_turn_mask = (
            (rand >= p3)
            &
            (rand < p4)
        )

        pivot_turn_mask = (
            (rand >= p4)
            &
            (rand < p5)
        )

        combined_mask = (
            rand >= p5
        )

        new_commands = torch.zeros(
            n_envs_change,
            4,
            device=self.device,
        )

                                                                
                  
                                                                

                                

                                                                
                 
                                                                

        if torch.any(
            forward_mask
        ):

            n = int(
                torch.sum(
                    forward_mask
                ).item()
            )

            new_commands[
                forward_mask,
                0
            ] = (
                torch.rand(
                    n,
                    device=self.device,
                )
                * (
                    self.cfg.forward_vx_max
                    - self.cfg.forward_vx_min
                )
                + self.cfg.forward_vx_min
            )

            new_commands[
                forward_mask,
                1
            ] = (
                torch.rand(
                    n,
                    device=self.device,
                )
                - 0.5
            ) * 0.10

            new_commands[
                forward_mask,
                2
            ] = (
                torch.rand(
                    n,
                    device=self.device,
                )
                - 0.5
            ) * 0.10

            new_commands[
                forward_mask,
                3
            ] = (
                torch.rand(
                    n,
                    device=self.device,
                )
                * 0.4
                + 0.6
            )

                                                                
                    
                                                                

        if torch.any(
            gentle_turn_mask
        ):

            n = int(
                torch.sum(
                    gentle_turn_mask
                ).item()
            )

            new_commands[
                gentle_turn_mask,
                0
            ] = (
                torch.rand(
                    n,
                    device=self.device,
                )
                * (
                    self.cfg.gentle_turn_vx_max
                    - self.cfg.gentle_turn_vx_min
                )
                + self.cfg.gentle_turn_vx_min
            )

            new_commands[
                gentle_turn_mask,
                1
            ] = (
                torch.rand(
                    n,
                    device=self.device,
                )
                - 0.5
            ) * 0.20

            magnitude = (
                torch.rand(
                    n,
                    device=self.device,
                )
                * self.cfg.gentle_turn_w_max
            )

            sign = torch.where(
                torch.rand(
                    n,
                    device=self.device,
                ) > 0.5,
                1.0,
                -1.0,
            )

            new_commands[
                gentle_turn_mask,
                2
            ] = magnitude * sign

            new_commands[
                gentle_turn_mask,
                3
            ] = (
                torch.rand(
                    n,
                    device=self.device,
                )
                * 0.4
                + 0.6
            )

                                                                
                     
                                                                

        if torch.any(
            hard_turn_mask
        ):

            n = int(
                torch.sum(
                    hard_turn_mask
                ).item()
            )

            new_commands[
                hard_turn_mask,
                0
            ] = (
                torch.rand(
                    n,
                    device=self.device,
                )
                * (
                    self.cfg.hard_turn_vx_max
                    - self.cfg.hard_turn_vx_min
                )
                + self.cfg.hard_turn_vx_min
            )

            new_commands[
                hard_turn_mask,
                1
            ] = (
                torch.rand(
                    n,
                    device=self.device,
                )
                - 0.5
            ) * 0.15

            magnitude = (
                torch.rand(
                    n,
                    device=self.device,
                )
                * (
                    self.cfg.hard_turn_w_max
                    - self.cfg.hard_turn_w_min
                )
                + self.cfg.hard_turn_w_min
            )

            sign = torch.where(
                torch.rand(
                    n,
                    device=self.device,
                ) > 0.5,
                1.0,
                -1.0,
            )

            new_commands[
                hard_turn_mask,
                2
            ] = magnitude * sign

            new_commands[
                hard_turn_mask,
                3
            ] = (
                torch.rand(
                    n,
                    device=self.device,
                )
                * 0.35
                + 0.65
            )

                                                                
               
                                                                

        if torch.any(
            pivot_turn_mask
        ):

            n = int(
                torch.sum(
                    pivot_turn_mask
                ).item()
            )

            new_commands[
                pivot_turn_mask,
                0
            ] = (
                torch.rand(
                    n,
                    device=self.device,
                )
                * self.cfg.pivot_vx_max
            )

            new_commands[
                pivot_turn_mask,
                1
            ] = (
                torch.rand(
                    n,
                    device=self.device,
                )
                - 0.5
            ) * 0.10

            magnitude = (
                torch.rand(
                    n,
                    device=self.device,
                )
                * (
                    self.cfg.pivot_w_max
                    - self.cfg.pivot_w_min
                )
                + self.cfg.pivot_w_min
            )

            sign = torch.where(
                torch.rand(
                    n,
                    device=self.device,
                ) > 0.5,
                1.0,
                -1.0,
            )

            new_commands[
                pivot_turn_mask,
                2
            ] = magnitude * sign

            new_commands[
                pivot_turn_mask,
                3
            ] = (
                torch.rand(
                    n,
                    device=self.device,
                )
                * 0.3
                + 0.7
            )

                                                                
                    
                                                                

        if torch.any(
            combined_mask
        ):

            n = int(
                torch.sum(
                    combined_mask
                ).item()
            )

            new_commands[
                combined_mask,
                0
            ] = (
                torch.rand(
                    n,
                    device=self.device,
                )
                * (
                    self.cfg.combined_vx_max
                    - self.cfg.combined_vx_min
                )
                + self.cfg.combined_vx_min
            )

            new_commands[
                combined_mask,
                1
            ] = (
                torch.rand(
                    n,
                    device=self.device,
                )
                - 0.5
            ) * (
                2.0
                * self.cfg.combined_vy_max
            )

            magnitude = (
                torch.rand(
                    n,
                    device=self.device,
                )
                * self.cfg.combined_w_max
            )

            sign = torch.where(
                torch.rand(
                    n,
                    device=self.device,
                ) > 0.5,
                1.0,
                -1.0,
            )

            new_commands[
                combined_mask,
                2
            ] = magnitude * sign

            new_commands[
                combined_mask,
                3
            ] = (
                torch.rand(
                    n,
                    device=self.device,
                )
                * 0.4
                + 0.6
            )

        self._commands[
            env_ids
        ] = new_commands

                                                                
                   
                                                                

    def _get_observations(self) -> dict:

        self._previous_actions = (
            self._actions.clone()
        )

                                                                
               
                                                                

        joint_pos = (
            self._robot.data.joint_pos[
                :,
                self._leg_joint_indices,
            ]
        )

        joint_vel = (
            self._robot.data.joint_vel[
                :,
                self._leg_joint_indices,
            ]
        )

        joint_pos_rel = (
            joint_pos
            - self._robot.data.default_joint_pos[
                :,
                self._leg_joint_indices,
            ]
        )

                                                                
               
                                                                

        arm_pos = (
            self._robot.data.joint_pos[
                :,
                self._arm_joint_indices,
            ]
        )

        arm_pos_rel = (
            arm_pos
            - self._robot.data.default_joint_pos[
                :,
                self._arm_joint_indices,
            ]
        )

                                                                
                       
                                                                

        payload_mass_norm = (
            self._payload_mass
            / self.cfg.payload_mass_normalization
        )

        payload_mass_norm = torch.clamp(
            payload_mass_norm,
            0.0,
            1.0,
        ).unsqueeze(-1)

                                                                
                           
                                                                

        obs = torch.cat(
            [

                self._robot.data.root_lin_vel_b,

                self._robot.data.root_ang_vel_b,

                self._robot.data.projected_gravity_b,

                self._commands,

                joint_pos_rel,

                joint_vel,

                self._actions,

                arm_pos_rel,

                payload_mass_norm,

            ],
            dim=-1,
        )

        return {
            "policy": obs
        }

                                                                
            
                                                                

    def _get_rewards(
        self,
    ) -> torch.Tensor:

                                                                
                  
                                                                

        linear_cmd_mag = torch.norm(
            self._commands[
                :,
                :2,
            ],
            dim=1,
        )

        angular_cmd_mag = torch.abs(
            self._commands[
                :,
                2,
            ]
        )

        actual_vel_xy = torch.norm(
            self._robot.data.root_lin_vel_b[
                :,
                :2,
            ],
            dim=1,
        )

        is_standing = (
            (linear_cmd_mag < 0.1)
            &
            (angular_cmd_mag < 0.1)
        )

                                                                
                         
                                                                

        lin_vel_error = torch.sum(
            torch.square(
                self._commands[
                    :,
                    :2,
                ]
                - self._robot.data.root_lin_vel_b[
                    :,
                    :2,
                ]
            ),
            dim=1,
        )

        lin_vel_tracking = torch.exp(
            -lin_vel_error / 0.25
        )

                                                                
                          
                                                                

        ang_vel_error = torch.square(
            self._commands[
                :,
                2,
            ]
            - self._robot.data.root_ang_vel_b[
                :,
                2,
            ]
        )

        ang_vel_tracking = torch.exp(
            -ang_vel_error / 0.25
        )

                                                                
                  
                                                                

        standing_penalty = (
            actual_vel_xy
            * is_standing.float()
        )

                                                                
                      
                                                                

        feet_ids = self._feet_ids

        first_contact = (
            self._contact_sensor.compute_first_contact(
                self.step_dt
            )[
                :,
                feet_ids,
            ]
        )

        last_air_time = (
            self._contact_sensor.data.last_air_time[
                :,
                feet_ids,
            ]
        )

        avg_air_time = torch.mean(
            last_air_time,
            dim=1,
        )

        standing_air_time_penalty = (
            avg_air_time
            * is_standing.float()
        )

                                                                
                            
                                                                

        z_vel_penalty = torch.square(
            self._robot.data.root_lin_vel_b[
                :,
                2,
            ]
        )

                                                                
                            
                                                                

        ang_vel_xy_penalty = torch.sum(
            torch.square(
                self._robot.data.root_ang_vel_b[
                    :,
                    :2,
                ]
            ),
            dim=1,
        )

                                                                
                
                                                                

        joint_torque_penalty = torch.sum(
            torch.square(
                self._robot.data.applied_torque[
                    :,
                    self._leg_joint_indices,
                ]
            ),
            dim=1,
        )

                                                                
                      
                                                                

        joint_accel_penalty = torch.sum(
            torch.square(
                self._robot.data.joint_acc[
                    :,
                    self._leg_joint_indices,
                ]
            ),
            dim=1,
        )

                                                                
                     
                                                                

        action_rate_penalty = torch.sum(
            torch.square(
                self._actions
                - self._previous_actions
            ),
            dim=1,
        )

                                                                
                  
                                                                

        is_moving = (
            (linear_cmd_mag > 0.1)
            |
            (angular_cmd_mag > 0.1)
        )

        air_time_reward = torch.sum(
            torch.clamp(
                last_air_time - 0.1,
                min=0.0,
            )
            * first_contact,
            dim=1,
        ) * is_moving.float()

                                                                
                              
                                                                

        net_contact_forces = (
            self._contact_sensor.data.net_forces_w_history
        )

        undesired_ids = self._undesired_contact_body_ids
        is_contact = torch.max(
            torch.norm(
                net_contact_forces[
                    :,
                    :,
                    undesired_ids,
                ],
                dim=-1,
            ),
            dim=1,
        )[0] > 1.0

        contacts = torch.sum(
            is_contact,
            dim=1,
        )

                                                                
                     
                                                                

        flat_orientation = torch.sum(
            torch.square(
                self._robot.data.projected_gravity_b[
                    :,
                    :2,
                ]
            ),
            dim=1,
        )

                                                                
                
                                                                

        rewards = {

            "lin_vel_tracking":
                lin_vel_tracking
                * self.cfg.lin_vel_tracking_scale
                * self.step_dt,

            "lin_vel_error":
                lin_vel_error
                * self.cfg.lin_vel_error_scale
                * self.step_dt,

            "ang_vel_tracking":
                ang_vel_tracking
                * self.cfg.ang_vel_tracking_scale
                * self.step_dt,

            "ang_vel_error":
                ang_vel_error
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
                list(rewards.values())
            ),
            dim=0,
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
                    2,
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
                "\n"
                + "=" * 80
            )

            print(
                f"STEP: "
                f"{self._step_count:,} | "
                f"Episodes: "
                f"{self._episode_count:,}"
            )

            print(
                "=" * 80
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
                    (linear_cmd_mag < 0.1)
                    &
                    (angular_cmd_mag < 0.1)
                ).float()
            ).item()

                                                                
                                
                                                                

            print(
                "\n📊 MÉTRICAS PROMEDIO:"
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
                f"{standing_ratio:.1%}"
            )

            print(
                f"  • Tracking Error (L2): "
                f"{avg_tracking_error:.4f}"
            )

                                                                
                   
                                                                

            avg_payload = torch.mean(
                self._payload_mass
            ).item()

            max_payload = torch.max(
                self._payload_mass
            ).item()

            print(
                "\n📦 MÉTRICAS DE CARGA:"
            )

            print(
                f"  • Masa Media:           "
                f"{avg_payload:.3f} kg"
            )

            print(
                f"  • Masa Máxima Batch:    "
                f"{max_payload:.3f} kg"
            )

                                                                
                   
                                                                

            turning_mask = (
                angular_cmd_mag
                > 0.4
            )

            if torch.any(
                turning_mask
            ):

                turn_error = torch.mean(
                    torch.abs(
                        self._commands[
                            turning_mask,
                            2,
                        ]
                        -
                        self._robot.data.root_ang_vel_b[
                            turning_mask,
                            2,
                        ]
                    )
                ).item()

                turn_orientation = torch.mean(
                    flat_orientation[
                        turning_mask
                    ]
                ).item()

                print(
                    "\n🔄 MÉTRICAS DE GIRO:"
                )

                print(
                    f"  • Turn Tracking Error: "
                    f"{turn_error:.4f}"
                )

                print(
                    f"  • Turn Orientation:     "
                    f"{turn_orientation:.5f}"
                )

                                                                
                              
                                                                

            print(
                "\n🎯 REWARDS BREAKDOWN:"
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

                print(
                    f"  {symbol} "
                    f"{key:.<32} "
                    f"{avg_component:+.6f}"
                )

                                                                
                         
                                                                

            avg_cmd_magnitude = (
                torch.mean(
                    linear_cmd_mag
                ).item()
            )

            avg_angular_cmd = (
                torch.mean(
                    angular_cmd_mag
                ).item()
            )

            avg_action_rate = (
                torch.mean(
                    action_rate_penalty
                ).item()
            )

            avg_contacts = (
                torch.mean(
                    contacts.float()
                ).item()
            )

            avg_orientation = (
                torch.mean(
                    flat_orientation
                ).item()
            )

            avg_action = (
                torch.mean(
                    torch.abs(
                        self._actions
                    )
                ).item()
            )

            max_action = (
                torch.max(
                    torch.abs(
                        self._actions
                    )
                ).item()
            )

            print(
                "\n📈 MÉTRICAS ADICIONALES:"
            )

            print(
                f"  • Comando Linear Avg:  "
                f"{avg_cmd_magnitude:.3f} m/s"
            )

            print(
                f"  • Comando Angular Avg: "
                f"{avg_angular_cmd:.3f} rad/s"
            )

            print(
                f"  • Action Abs Mean:      "
                f"{avg_action:.3f}"
            )

            print(
                f"  • Action Abs Max:       "
                f"{max_action:.3f}"
            )

            print(
                f"  • Action Rate:          "
                f"{avg_action_rate:.3f}"
            )

            print(
                f"  • Contactos Ind.:       "
                f"{avg_contacts:.3f}"
            )

            print(
                f"  • Error Orientación:    "
                f"{avg_orientation:.5f}"
            )

                                                                
                      
                                                                

            if standing_ratio > 0.05:

                standing_envs = (
                    (linear_cmd_mag < 0.1)
                    &
                    (angular_cmd_mag < 0.1)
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

                    print(
                        f"  • Standing Vel Avg:     "
                        f"{avg_standing_vel:.4f} m/s"
                    )

            print(
                "=" * 80
                + "\n"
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
        self,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
    ]:

        time_out = (
            self.episode_length_buf
            >= self.max_episode_length - 1
        )

        net_contact_forces = (
            self._contact_sensor.data.net_forces_w_history
        )

        base_ids = self._base_id

        died = torch.any(
            torch.max(
                torch.norm(
                    net_contact_forces[
                        :,
                        :,
                        base_ids,
                    ],
                    dim=-1,
                ),
                dim=1,
            )[0]
            > 1.0,
            dim=1,
        )

        return died, time_out

                                                                
                    
                                                                

    def _sample_payload_mass(
        self,
        env_ids: torch.Tensor,
    ) -> torch.Tensor:

           

        n = len(env_ids)

        masses = (
            torch.rand(
                n,
                device=self.device,
            )
            * (
                self.cfg.payload_mass_max
                - self.cfg.payload_mass_min
            )
            + self.cfg.payload_mass_min
        )

        self._payload_mass[
            env_ids
        ] = masses

        return masses

                                                                
                            
                                                                

    def _apply_payload_mass(
        self,
        env_ids: torch.Tensor,
    ):

                                                                    
                                                                
        env_ids_cpu = env_ids.detach().cpu()

                                                                    
                                    
                                                                    

        masses = (
            self._payload.root_physx_view
            .get_masses()
        )

                                                                    
                                   
                                                                    

        masses[
            env_ids_cpu,
            0
        ] = (
            self._payload.data.default_mass[
                env_ids_cpu,
                0
            ].clone()
        )

                                                                    
                                   
                                                                    
         
                                
         
                                                  
         
                                                                    

        sampled_masses = (
            torch.rand(
                len(env_ids_cpu),
                device=masses.device,
                dtype=masses.dtype,
            )
            * (
                self.cfg.payload_mass_max
                - self.cfg.payload_mass_min
            )
            + self.cfg.payload_mass_min
        )

                                                                    
                        
                                                                    

        physical_masses = torch.clamp(
            sampled_masses,
            min=self.cfg.payload_physical_mass_floor,
        )

                                                                    
                              
                                                                    

        masses[
            env_ids_cpu,
            0
        ] = physical_masses

                                                                    
                                    
                                                                    

        self._payload.root_physx_view.set_masses(
            masses,
            env_ids_cpu,
        )

                                                                    
                             
                                                                    

        inertias = (
            self._payload.root_physx_view
            .get_inertias()
        )

        default_inertias = (
            self._payload.data.default_inertia
        )

        default_masses = (
            self._payload.data.default_mass
        )

                                                                    
                                          
                                                                    

        ratios = (
            physical_masses
            /
            default_masses[
                env_ids_cpu,
                0
            ].clamp(min=1e-8)
        )

        inertias[
            env_ids_cpu
        ] = (
            default_inertias[
                env_ids_cpu
            ]
            * ratios.unsqueeze(-1)
        )

                                                                    
                                        
                                                                    

        self._payload.root_physx_view.set_inertias(
            inertias,
            env_ids_cpu,
        )

                                                                    
                                            
                                                                    

        self._payload_mass[
            env_ids
        ] = sampled_masses.to(
            device=self.device,
            dtype=torch.float32,
        )

                                                                    
                                
                                                                    

        if self._step_count == 0:

            print(
                "\n[CARGA] Randomización inicial de masa:"
            )

            print(
                f"    Masa conceptual min : "
                f"{sampled_masses.min().item():.4f} kg"
            )

            print(
                f"    Masa conceptual max : "
                f"{sampled_masses.max().item():.4f} kg"
            )

            print(
                f"    Masa conceptual avg : "
                f"{sampled_masses.mean().item():.4f} kg"
            )

            print(
                f"    Masa física min     : "
                f"{physical_masses.min().item():.4f} kg"
            )

            print(
                f"    Masa física max     : "
                f"{physical_masses.max().item():.4f} kg"
            )
                                                                
           
                                                                

    def _reset_idx(
        self,
        env_ids: torch.Tensor | None,
    ):
                                                                    
                             
                                                                    

        if env_ids is None or len(env_ids) == self.num_envs:
            env_ids = self._robot._ALL_INDICES

        if len(env_ids) == 0:
            return

        self._episode_count += len(env_ids)

                                                                    
                            
                                                                    

        self._robot.reset(env_ids)

                                                                    
                                                        
        self._payload.reset(env_ids)

        super()._reset_idx(env_ids)

                                                                    
                               
                                                                    

        if len(env_ids) == self.num_envs:
            self.episode_length_buf[:] = torch.randint_like(
                self.episode_length_buf,
                high=int(self.max_episode_length),
            )

                                                                    
                              
                                                                    

        self._actions[env_ids] = 0.0
        self._previous_actions[env_ids] = 0.0

                                                                    
                              
                                                                    

        self._commands[env_ids] = 0.0
        self._command_counter[env_ids] = 0

                                                                    
                               
                                                                    

        self._settling_counter[env_ids] = 0

                                                                    
                               
                                                                    

        self._sample_carry_pose(env_ids)

                                                                    
                                               
                                                                    

        joint_pos = (
            self._robot.data.default_joint_pos[env_ids].clone()
        )

        joint_vel = (
            self._robot.data.default_joint_vel[env_ids].clone()
        )

        default_root_state = (
            self._robot.data.default_root_state[env_ids].clone()
        )

                                         
        default_root_state[:, :3] += (
            self._terrain.env_origins[env_ids]
        )

                                                                    
                        
                                                                    

        joint_pos[:, self._arm_joint_indices] = (
            self._carry_target[env_ids]
        )

                                                                    
                         
                                                                    

        if len(self._gripper_joint_indices) > 0:
            joint_pos[:, self._gripper_joint_indices] = 1.2

                                                                    
                                      
                                                                    

        self._robot.write_root_pose_to_sim(
            default_root_state[:, :7],
            env_ids,
        )

        self._robot.write_root_velocity_to_sim(
            default_root_state[:, 7:],
            env_ids,
        )

        self._robot.write_joint_state_to_sim(
            joint_pos,
            joint_vel,
            None,
            env_ids,
        )



                                                                    
                                         
                                                                    

        self._apply_payload_mass(env_ids)

                                                                    
                         
         
                     
         
                                                       
         
                                                           
         
                                                     
                                           
         
                                                         
                                
                                                                    

                                                                    
                           
                                                                    

        extras = {}

        for key in self._episode_sums.keys():

            episodic_sum_avg = torch.mean(
                self._episode_sums[key][env_ids]
            )

            extras[
                "Episode_Reward/" + key
            ] = (
                episodic_sum_avg
                / self.max_episode_length_s
            )

            self._episode_sums[key][env_ids] = 0.0

        self.extras["log"] = {}
        self.extras["log"].update(extras)

                                                                    
                           
                                                                    

        extras = {}

        extras[
            "Episode_Termination/base_contact"
        ] = torch.count_nonzero(
            self.reset_terminated[env_ids]
        ).item()

        extras[
            "Episode_Termination/time_out"
        ] = torch.count_nonzero(
            self.reset_time_outs[env_ids]
        ).item()

        self.extras["log"].update(extras)
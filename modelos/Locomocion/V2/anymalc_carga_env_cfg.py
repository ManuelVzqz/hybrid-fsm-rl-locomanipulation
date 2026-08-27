from __future__ import annotations


import isaaclab.sim as sim_utils

from pathlib import Path

from isaaclab.assets import (
    ArticulationCfg,
    RigidObjectCfg,
)

from isaaclab.envs import DirectRLEnvCfg

from isaaclab.scene import InteractiveSceneCfg

from isaaclab.sensors import ContactSensorCfg

from isaaclab.sim import SimulationCfg

from isaaclab.terrains import TerrainImporterCfg

from isaaclab.utils import configclass

from isaaclab.actuators import ImplicitActuatorCfg


REPOSITORY_ROOT = (
    Path(__file__).resolve().parents[3]
)


ASSETS_DIR = (
    REPOSITORY_ROOT / "assets"
)


@configclass
class AnymalConCargaEnvCfg(
    DirectRLEnvCfg
):


    episode_length_s = 30.0

    decimation = 4

    action_scale = 0.5

    action_space = 12

    observation_space = 56

    state_space = 0


    sim: SimulationCfg = SimulationCfg(

        dt=1 / 200,

        render_interval=decimation,

        physics_material=sim_utils.RigidBodyMaterialCfg(

            friction_combine_mode="multiply",

            restitution_combine_mode="multiply",

            static_friction=1.0,

            dynamic_friction=1.0,

            restitution=0.0,

        ),

    )


    terrain = TerrainImporterCfg(

        prim_path="/World/ground",

        terrain_type="plane",

        collision_group=-1,

        physics_material=sim_utils.RigidBodyMaterialCfg(

            static_friction=1.0,

            dynamic_friction=1.0,

            restitution=0.0,

        ),

        debug_vis=False,

    )


    scene: InteractiveSceneCfg = InteractiveSceneCfg(

        num_envs=4096,

        env_spacing=4.0,

        replicate_physics=True,

    )


    robot: ArticulationCfg = ArticulationCfg(

        prim_path="/World/envs/env_.*/Robot",

        spawn=sim_utils.UsdFileCfg(

            usd_path=str(

                ASSETS_DIR
                / "Kinova_Manual_Final_Flatten.usd"

            ),

            activate_contact_sensors=True,

            rigid_props=sim_utils.RigidBodyPropertiesCfg(

                disable_gravity=False,

                max_depenetration_velocity=1.0,

            ),

            articulation_props=(

                sim_utils.ArticulationRootPropertiesCfg(

                    enabled_self_collisions=True,

                    solver_position_iteration_count=8,

                    solver_velocity_iteration_count=1,

                )

            ),

        ),

        init_state=(

            ArticulationCfg.InitialStateCfg(

                pos=(
                    0.0,
                    0.0,
                    0.6
                ),

                joint_pos={

                    ".*HAA": 0.0,

                    ".*F_HFE": 0.4,

                    ".*H_HFE": -0.4,

                    ".*F_KFE": -0.8,

                    ".*H_KFE": 0.8,


                    "j2n6s300_joint_1": 0.0,

                    "j2n6s300_joint_2": 3.8,

                    "j2n6s300_joint_3": 2.6,

                    "j2n6s300_joint_4": 0.0,

                    "j2n6s300_joint_5": 2.2,

                    "j2n6s300_joint_6": 0.0,


                    "j2n6s300_joint_finger_.*": 1.2,

                },

            )

        ),

        actuators={

            "legs": ImplicitActuatorCfg(

                joint_names_expr=[

                    ".*HAA",

                    ".*HFE",

                    ".*KFE",

                ],

                effort_limit=80.0,

                stiffness=80.0,

                damping=2.0,

            ),


            "arm": ImplicitActuatorCfg(

                joint_names_expr=[

                    "j2n6s300_joint_[1-6]"

                ],

                effort_limit={

                    "j2n6s300_joint_[1-2]": 120.0,

                    "j2n6s300_joint_3": 60.0,

                    "j2n6s300_joint_[4-6]": 30.0,

                },

                stiffness={

                    "j2n6s300_joint_[1-3]": 50.0,

                    "j2n6s300_joint_[4-6]": 25.0,

                },

                damping={

                    "j2n6s300_joint_[1-3]": 5.0,

                    "j2n6s300_joint_[4-6]": 2.5,

                },

            ),


            "gripper": ImplicitActuatorCfg(

                joint_names_expr=[

                    "j2n6s300_joint_finger_.*"

                ],

                effort_limit=20.0,

                stiffness=50.0,

                damping=10.0,

            ),

        },

    )


    payload: RigidObjectCfg = RigidObjectCfg(

        prim_path="/World/envs/env_.*/Payload",

        spawn=sim_utils.CuboidCfg(

            size=(
                0.1,
                0.1,
                0.1
            ),

            visual_material=(

                sim_utils.PreviewSurfaceCfg(

                    diffuse_color=(
                        0.75,
                        0.53,
                        0.30
                    )

                )

            ),

            physics_material=(

                sim_utils.RigidBodyMaterialCfg(

                    static_friction=1.0,

                    dynamic_friction=1.0,

                    restitution=0.0,

                )

            ),


            mass_props=sim_utils.MassPropertiesCfg(

                mass=0.05

            ),


            rigid_props=(

                sim_utils.RigidBodyPropertiesCfg(

                    disable_gravity=False,

                    kinematic_enabled=False,

                    max_depenetration_velocity=1.0,

                )

            ),


            collision_props=(

                sim_utils.CollisionPropertiesCfg(

                    collision_enabled=True

                )

            ),

        ),


        init_state=(

            RigidObjectCfg.InitialStateCfg(

                pos=(
                    0.0,
                    0.0,
                    0.5
                ),

                rot=(
                    1.0,
                    0.0,
                    0.0,
                    0.0
                ),

            )

        ),

    )


    contact_sensor: ContactSensorCfg = ContactSensorCfg(

        prim_path="/World/envs/env_.*/Robot/.*",

        history_length=3,

        update_period=0.005,

        track_air_time=True,

    )


    lin_vel_tracking_scale = 3.0

    lin_vel_error_scale = -2.0


    ang_vel_tracking_scale = 2.0

    ang_vel_error_scale = -1.5


    standing_penalty_scale = -5.0

    standing_air_time_penalty_scale = -1.5


    z_vel_penalty_scale = -1.0

    ang_vel_xy_penalty_scale = -0.10


    joint_torque_penalty_scale = -1.0e-5

    joint_accel_penalty_scale = -1.0e-7


    action_rate_penalty_scale = -0.02


    feet_air_time_scale = 0.0


    undesired_contact_scale = -1.0

    flat_orientation_scale = -2.5


    command_change_interval = 40


    standing_command_prob = 0.20

    forward_command_prob = 0.20

    gentle_turn_command_prob = 0.20

    hard_turn_command_prob = 0.20

    pivot_turn_command_prob = 0.10

    combined_command_prob = 0.10


    forward_vx_min = 0.20

    forward_vx_max = 1.00


    lateral_vy_max = 0.40


    gentle_turn_vx_min = 0.20

    gentle_turn_vx_max = 0.70

    gentle_turn_w_max = 0.70


    hard_turn_vx_min = 0.05

    hard_turn_vx_max = 0.40

    hard_turn_w_min = 0.70

    hard_turn_w_max = 1.20


    pivot_vx_max = 0.15

    pivot_w_min = 0.80

    pivot_w_max = 1.40


    combined_vx_min = 0.10

    combined_vx_max = 0.80

    combined_vy_max = 0.40

    combined_w_max = 1.20


    carry_arm_pose = (

        0.0,

        3.80,

        2.60,

        0.0,

        2.20,

        0.0,

    )


    carry_arm_jitter = 0.15


    payload_mass_min = 0.0

    payload_mass_max = 0.5


    payload_physical_mass_floor = 0.01


    payload_mass_normalization = 0.5


    payload_attachment_offset = (

        0.0,

        0.0,

        -0.19,

    )


    settling_time_s = 0.5


    randomize_robot_base_mass = True

    robot_base_mass_variation = 2.0
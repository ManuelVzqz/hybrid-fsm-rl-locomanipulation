import isaaclab.envs.mdp as mdp

import isaaclab.sim as sim_utils

from pathlib import Path

from isaaclab.assets import ArticulationCfg

from isaaclab.envs import DirectRLEnvCfg

from isaaclab.managers import (
    EventTermCfg as EventTerm,
    SceneEntityCfg,
)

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
class EventCfg:

    physics_material = EventTerm(

        func=mdp.randomize_rigid_body_material,

        mode="startup",

        params={

            "asset_cfg": SceneEntityCfg(
                "robot",
                body_names=".*"
            ),

            "static_friction_range": (
                0.8,
                0.8
            ),

            "dynamic_friction_range": (
                0.6,
                0.6
            ),

            "restitution_range": (
                0.0,
                0.0
            ),

            "num_buckets": 64,

        },

    )


    add_base_mass = EventTerm(

        func=mdp.randomize_rigid_body_mass,

        mode="startup",

        params={

            "asset_cfg": SceneEntityCfg(
                "robot",
                body_names="base"
            ),

            "mass_distribution_params": (
                -5.0,
                5.0
            ),

            "operation": "add",

        },

    )


@configclass
class AnymalConBrazoEnvCfg(
    DirectRLEnvCfg
):

    episode_length_s = 30.0

    decimation = 4

    action_scale = 0.5

    action_space = 12

    observation_space = 55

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

            friction_combine_mode="multiply",

            restitution_combine_mode="multiply",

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


    events: EventCfg = EventCfg()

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

            articulation_props=sim_utils.ArticulationRootPropertiesCfg(

                enabled_self_collisions=True,

                solver_position_iteration_count=8,

                solver_velocity_iteration_count=1,

            ),

        ),

        init_state=ArticulationCfg.InitialStateCfg(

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

                "j2n6s300_joint_2": 1.57,

                "j2n6s300_joint_3": 1.57,

                "j2n6s300_joint_4": 0.0,

                "j2n6s300_joint_5": 1.57,

                "j2n6s300_joint_6": 0.0,


                "j2n6s300_joint_finger_.*": 0.0,

            },

        ),

        actuators={

            "legs": ImplicitActuatorCfg(

                joint_names_expr=[
                    ".*HAA",
                    ".*HFE",
                    ".*KFE"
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


    contact_sensor: ContactSensorCfg = ContactSensorCfg(

        prim_path="/World/envs/env_.*/Robot/.*",

        history_length=3,

        update_period=0.005,

        track_air_time=True,

    )


    lin_vel_tracking_scale = 3.0

    lin_vel_error_scale = -2.0

    ang_vel_tracking_scale = 1.5

    ang_vel_error_scale = -1.0


    standing_penalty_scale = -6.0

    standing_air_time_penalty_scale = -2.0


    z_vel_penalty_scale = -1.0

    ang_vel_xy_penalty_scale = -0.05

    joint_torque_penalty_scale = -1.0e-5

    joint_accel_penalty_scale = -1.0e-7

    action_rate_penalty_scale = -0.02


    feet_air_time_scale = 0.0


    undesired_contact_scale = -1.0

    flat_orientation_scale = -2.0


    command_change_interval = 100

    standing_command_prob = 0.35

    low_speed_command_prob = 0.35
import isaaclab.envs.mdp as mdp

import isaaclab.sim as sim_utils

from pathlib import Path

from isaaclab.assets import (
    ArticulationCfg,
    RigidObjectCfg,
)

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
    Path(__file__).resolve().parents[2]
)


ASSETS_DIR = (
    REPOSITORY_ROOT / "assets"
)


@configclass
class EventCfg:

    pass


@configclass
class AnymalKinovaPickupEnvCfg(
    DirectRLEnvCfg
):

    sim: SimulationCfg = SimulationCfg(

        dt=1 / 200,

        render_interval=4,

        physics_material=sim_utils.RigidBodyMaterialCfg(

            friction_combine_mode="multiply",

            restitution_combine_mode="multiply",

            static_friction=1.0,

            dynamic_friction=1.0,

            restitution=0.0,

        ),

    )


    action_scale: float = 0.5

    episode_length_s = 40.0

    decimation = 4


    action_space = 7

    observation_space = 28

    state_space = 0


    scene: InteractiveSceneCfg = InteractiveSceneCfg(

        num_envs=2048,

        env_spacing=8.0,

        replicate_physics=True,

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

                fix_root_link=True,

            ),

        ),

        init_state=ArticulationCfg.InitialStateCfg(

            pos=(
                0.0,
                0.0,
                0.52,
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


                "j2n6s300_joint_finger_.*": 0.0,

            },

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


    contact_sensor: ContactSensorCfg = ContactSensorCfg(

        prim_path="/World/envs/env_.*/Robot/.*",

        history_length=3,

        update_period=0.005,

        track_air_time=True,

    )


    caja: RigidObjectCfg = RigidObjectCfg(

        prim_path="/World/envs/env_.*/Caja",

        spawn=sim_utils.CuboidCfg(

            size=(
                0.1,
                0.1,
                0.1,
            ),

            visual_material=sim_utils.PreviewSurfaceCfg(

                diffuse_color=(
                    1.0,
                    0.0,
                    0.0,
                ),

            ),

            physics_material=sim_utils.RigidBodyMaterialCfg(

                static_friction=5.0,

                dynamic_friction=5.0,

                restitution=0.0,

            ),

            mass_props=sim_utils.MassPropertiesCfg(

                mass=0.5,

            ),

            rigid_props=sim_utils.RigidBodyPropertiesCfg(

                disable_gravity=False,

                kinematic_enabled=False,

            ),

            collision_props=sim_utils.CollisionPropertiesCfg(),

        ),

        init_state=RigidObjectCfg.InitialStateCfg(

            pos=(
                0.3,
                0.0,
                0.05,
            ),

        ),

    )


    events: EventCfg = EventCfg()


    phase0_distance_threshold: float = 1.2

    phase0_ideal_distance: float = 0.65


    phase1_xy_threshold: float = 0.25

    phase1_orient_threshold: float = 0.90

    phase1_z_threshold: float = 0.25

    min_height_above_box: float = -0.10


    grasp_height_threshold: float = 0.5


    phase1_xy_max_dist: float = 0.4

    phase2_z_max_dist: float = 0.5


    navigation_reward_scale: float = 300.0

    orientation_reward_scale: float = 2000.0


    xy_alignment_reward_scale: float = 0.0

    z_descent_reward_scale: float = 0.0


    grasp_reward_scale: float = 0.0


    lift_reward_scale: float = 200000.0

    success_bonus: float = 500000.0


    phase_1_bonus: float = 5000.0

    phase_2_bonus: float = 15000.0

    phase_3_bonus: float = 30000.0


    action_rate_penalty_scale: float = -0.0001

    fall_penalty: float = -500.0

    drop_penalty: float = -3000.0

    time_penalty_scale: float = -0.001
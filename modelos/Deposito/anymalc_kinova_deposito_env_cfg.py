import math

from pathlib import Path

import isaaclab.sim as sim_utils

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
    Path(__file__).resolve().parents[2]
)

ASSETS_DIR = (
    REPOSITORY_ROOT / "assets"
)


@configclass
class AnymalcKinovaDepositoEnvCfg(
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

        )

    )


    action_scale: float = 0.5

    episode_length_s = 40.0

    decimation = 4


    action_space = 7

    observation_space = 22

    state_space = 0


    scene: InteractiveSceneCfg = InteractiveSceneCfg(

        num_envs=2048,

        env_spacing=4.0,

        replicate_physics=True

    )


    terrain = TerrainImporterCfg(

        prim_path="/World/ground",

        terrain_type="plane",

        collision_group=-1,

        physics_material=sim_utils.RigidBodyMaterialCfg(

            static_friction=1.0,

            dynamic_friction=1.0,

            restitution=0.0

        )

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

                max_depenetration_velocity=0.1

            ),

            articulation_props=(
                sim_utils.ArticulationRootPropertiesCfg(

                    enabled_self_collisions=False

                )
            ),

        ),

        init_state=ArticulationCfg.InitialStateCfg(

            pos=(
                0.0,
                0.0,
                0.52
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


                "j2n6s300_joint_finger_.*": 1.0,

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

                stiffness=200.0,

                damping=10.0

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

                effort_limit=50.0,

                stiffness=100.0,

                damping=10.0

            ),

        },

    )


    caja: RigidObjectCfg = RigidObjectCfg(

        prim_path="/World/envs/env_.*/Caja",

        spawn=sim_utils.CuboidCfg(

            size=(
                0.1,
                0.1,
                0.1
            ),

            visual_material=sim_utils.PreviewSurfaceCfg(

                diffuse_color=(
                    0.0,
                    1.0,
                    0.0
                )

            ),

            physics_material=sim_utils.RigidBodyMaterialCfg(

                static_friction=50.0,

                dynamic_friction=50.0,

                restitution=0.0

            ),

            mass_props=sim_utils.MassPropertiesCfg(

                mass=0.05

            ),


            rigid_props=sim_utils.RigidBodyPropertiesCfg(

                disable_gravity=False,

                kinematic_enabled=False,

            ),

            collision_props=sim_utils.CollisionPropertiesCfg(

                collision_enabled=True

            ),

        ),

        init_state=RigidObjectCfg.InitialStateCfg(

            pos=(
                0.0,
                0.0,
                1.0
            ),

        ),

    )


    estante: RigidObjectCfg = RigidObjectCfg(

        prim_path="/World/envs/env_.*/Estante",

        spawn=sim_utils.UsdFileCfg(

            usd_path=str(
                ASSETS_DIR
                / "Estante_Final_V2.usd"
            ),

            rigid_props=sim_utils.RigidBodyPropertiesCfg(

                kinematic_enabled=True,

                disable_gravity=True

            ),

            collision_props=sim_utils.CollisionPropertiesCfg(

                collision_enabled=True

            ),

        ),

        init_state=RigidObjectCfg.InitialStateCfg(

            pos=(
                1.45,
                1.0,
                0.0
            ),

            rot=(
                0.7071,
                0.0,
                0.0,
                0.7071
            )

        ),

    )


    marcador_deposito: RigidObjectCfg = RigidObjectCfg(

        prim_path="/World/envs/env_.*/MarcadorDeposito",

        spawn=sim_utils.SphereCfg(

            radius=0.05,

            visual_material=sim_utils.PreviewSurfaceCfg(

                diffuse_color=(
                    1.0,
                    0.0,
                    0.0
                )

            ),

            rigid_props=sim_utils.RigidBodyPropertiesCfg(

                kinematic_enabled=True,

                disable_gravity=True

            ),

        ),

        init_state=RigidObjectCfg.InitialStateCfg(

            pos=(
                0.85,
                0.0,
                0.5
            )

        ),

    )
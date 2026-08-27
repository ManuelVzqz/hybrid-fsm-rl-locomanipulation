from __future__ import annotations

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
                                

REPO_ROOT = Path(__file__).resolve().parents[2]

USD_ROOT = REPO_ROOT / "assets" / "usd"
CHECKPOINT_ROOT = REPO_ROOT / "checkpoints"


def _asset_path(filename: str) -> str:
    return str(USD_ROOT / filename)


def _checkpoint_path(
    category: str,
    filename: str,
) -> str:
    return str(
        CHECKPOINT_ROOT
        / category
        / filename
    )


                                                                  
       
                                                                  

def _make_robot_cfg(
    idx: int,
    init_x: float,
    init_y: float,
) -> ArticulationCfg:

    return ArticulationCfg(
        prim_path=f"/World/envs/env_.*/Robot_{idx}",

        spawn=sim_utils.UsdFileCfg(
            usd_path=_asset_path(
                "Kinova_Manual_Final_Flatten.usd"
            ),
            activate_contact_sensors=True,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=False,
                max_depenetration_velocity=0.1,
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=True,
            ),
        ),

        init_state=ArticulationCfg.InitialStateCfg(
            pos=(
                init_x,
                init_y,
                0.52,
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


                                                                  
      
                                                                  

def _make_caja_cfg(
    idx: int,
    init_x: float,
    init_y: float,
) -> RigidObjectCfg:

    return RigidObjectCfg(
        prim_path=f"/World/envs/env_.*/Caja_{idx}",

        spawn=sim_utils.CuboidCfg(
            size=(
                0.10,
                0.10,
                0.10,
            ),

            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(
                    0.75,
                    0.53,
                    0.30,
                ),
            ),

                                                        
                                    
            physics_material=sim_utils.RigidBodyMaterialCfg(
                static_friction=0.60,
                dynamic_friction=0.50,
                restitution=0.0,
            ),

            mass_props=sim_utils.MassPropertiesCfg(
                mass=0.50,
            ),

            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=False,
                kinematic_enabled=False,
            ),

            collision_props=sim_utils.CollisionPropertiesCfg(
                collision_enabled=True,
            ),
        ),

        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(
                init_x,
                init_y,
                0.055,
            ),
        ),
    )


                                                                  
            
                                                                  

def _make_marcador_cfg(
    idx: int,
    color: tuple[float, float, float],
    pos: tuple[float, float, float],
) -> RigidObjectCfg:

    return RigidObjectCfg(
        prim_path=f"/World/envs/env_.*/Marcador_{idx}",

        spawn=sim_utils.SphereCfg(
            visible=False,
            radius=0.05,

            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=color
            ),

            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                kinematic_enabled=True,
                disable_gravity=True,
            ),
        ),

        init_state=RigidObjectCfg.InitialStateCfg(
            pos=pos
        ),
    )


def _make_marcador_deposito_cfg(
    idx: int,
    pos: tuple[float, float, float],
) -> RigidObjectCfg:

    return RigidObjectCfg(
        prim_path=f"/World/envs/env_.*/MarcadorDeposito_{idx}",

        spawn=sim_utils.SphereCfg(
            visible=False,
            radius=0.05,

            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(
                    1.0,
                    0.0,
                    0.0,
                )
            ),

            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                kinematic_enabled=True,
                disable_gravity=True,
            ),
        ),

        init_state=RigidObjectCfg.InitialStateCfg(
            pos=pos
        ),
    )


def _make_contact_sensor_cfg(
    idx: int,
) -> ContactSensorCfg:

    return ContactSensorCfg(
        prim_path=f"/World/envs/env_.*/Robot_{idx}/.*",
        history_length=3,
        update_period=0.005,
        track_air_time=True,
    )


                                                                  
                         
                                                                  

@configclass
class AnymalcTransporteMulticajaSaEnvCfg(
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

    episode_length_s: float = 120.0
    decimation: int = 4

    action_space: int = 7
    observation_space: int = 29
    state_space: int = 0

    cajas_totales_por_env: int = -1

    locomotion_checkpoint: str = _checkpoint_path(
        "locomotion",
        "Locomocion.pt",
    )

    pickup_checkpoint: str = _checkpoint_path(
        "pickup",
        "Pickup.pt",
    )

    deposit_checkpoint: str = _checkpoint_path(
        "deposit",
        "Deposito.pt",
    )

    distancia_transicion: float = 0.52

    caja_min_dist: float = 2.0
    caja_max_dist: float = 4.5

    grasp_height_threshold: float = 0.4

    min_height_above_box: float = -0.10

    phase1_xy_threshold: float = 0.25

    avoidance_radius: float = 2.0
    avoidance_emergency_radius: float = 0.7
    avoidance_gain: float = 0.7

    scene: InteractiveSceneCfg = InteractiveSceneCfg(
        num_envs=64,
        env_spacing=0.0,
        replicate_physics=True,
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
    )

    num_robots: int = 3

    robot_0: ArticulationCfg = _make_robot_cfg(
        0,
        0.0,
        1.5,
    )

    robot_1: ArticulationCfg = _make_robot_cfg(
        1,
        0.0,
        -1.5,
    )

    robot_2: ArticulationCfg = _make_robot_cfg(
        2,
        1.5,
        0.0,
    )

    caja_0: RigidObjectCfg = _make_caja_cfg(
        0,
        3.0,
        -1.5,
    )

    caja_1: RigidObjectCfg = _make_caja_cfg(
        1,
        3.0,
        1.5,
    )

    caja_2: RigidObjectCfg = _make_caja_cfg(
        2,
        4.5,
        1.5,
    )

    marcador_0: RigidObjectCfg = _make_marcador_cfg(
        0,
        (0.0, 0.0, 1.0),
        (5.4, -0.6, 0.0),
    )

    marcador_1: RigidObjectCfg = _make_marcador_cfg(
        1,
        (0.0, 1.0, 1.0),
        (5.4, -1.8, 0.0),
    )

    marcador_2: RigidObjectCfg = _make_marcador_cfg(
        2,
        (1.0, 0.0, 1.0),
        (5.4, -3.0, 0.0),
    )

    marcador_3: RigidObjectCfg = _make_marcador_cfg(
        3,
        (1.0, 1.0, 1.0),
        (5.4, -4.2, 0.0),
    )

    marcador_deposito_0: RigidObjectCfg = (
        _make_marcador_deposito_cfg(
            0,
            (6.25, -0.6, 0.54),
        )
    )

    marcador_deposito_1: RigidObjectCfg = (
        _make_marcador_deposito_cfg(
            1,
            (6.25, -1.8, 0.54),
        )
    )

    marcador_deposito_2: RigidObjectCfg = (
        _make_marcador_deposito_cfg(
            2,
            (6.25, -3.0, 0.54),
        )
    )

    marcador_deposito_3: RigidObjectCfg = (
        _make_marcador_deposito_cfg(
            3,
            (6.25, -4.2, 0.54),
        )
    )

    contact_sensor_0: ContactSensorCfg = (
        _make_contact_sensor_cfg(0)
    )

    contact_sensor_1: ContactSensorCfg = (
        _make_contact_sensor_cfg(1)
    )

    contact_sensor_2: ContactSensorCfg = (
        _make_contact_sensor_cfg(2)
    )

    estante: RigidObjectCfg = RigidObjectCfg(
        prim_path="/World/envs/env_.*/Estante",

        spawn=sim_utils.UsdFileCfg(
            usd_path=_asset_path(
                "Estante_Final_Bajo2.usd"
            ),

            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                kinematic_enabled=True,
                disable_gravity=True,
            ),

            collision_props=sim_utils.CollisionPropertiesCfg(
                collision_enabled=True,
            ),
        ),

        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(
                6.85,
                0.0,
                0.0,
            ),

            rot=(
                0.7071,
                0.0,
                0.0,
                0.7071,
            ),
        ),
    )

    almacen_visual: RigidObjectCfg = RigidObjectCfg(
        prim_path="/World/envs/env_.*/AlmacenVisual",

        spawn=sim_utils.UsdFileCfg(
            usd_path=_asset_path(
                "Almacen_final.usd"
            ),

            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                kinematic_enabled=True,
                disable_gravity=True,
            ),
        ),

        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(
                2.0,
                0.0,
                0.0,
            ),

            rot=(
                1.0,
                0.0,
                0.0,
                0.0,
            ),
        ),
    )
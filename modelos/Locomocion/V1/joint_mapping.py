from __future__ import annotations


import torch


from isaaclab.assets import Articulation


_LEG_JOINT_ORDER = [

    "LF_HAA",
    "LF_HFE",
    "LF_KFE",

    "RF_HAA",
    "RF_HFE",
    "RF_KFE",

    "LH_HAA",
    "LH_HFE",
    "LH_KFE",

    "RH_HAA",
    "RH_HFE",
    "RH_KFE",

]


_ARM_JOINT_ORDER = [

    "j2n6s300_joint_1",
    "j2n6s300_joint_2",
    "j2n6s300_joint_3",

    "j2n6s300_joint_4",
    "j2n6s300_joint_5",
    "j2n6s300_joint_6",

]


_GRIPPER_PATTERN = (
    "j2n6s300_joint_finger_"
)



def get_leg_joint_indices(
    robot: Articulation,
    device: str
) -> torch.Tensor:

    name_to_idx = {
        name: i
        for i, name in enumerate(
            robot.joint_names
        )
    }


    missing = [
        j
        for j in _LEG_JOINT_ORDER
        if j not in name_to_idx
    ]


    if missing:

        raise ValueError(
            f"Juntas de patas no encontradas: {missing}\n"
            f"Juntas disponibles: {robot.joint_names}"
        )


    return torch.tensor(

        [
            name_to_idx[j]
            for j in _LEG_JOINT_ORDER
        ],

        device=device,

        dtype=torch.long

    )



def get_arm_joint_indices(
    robot: Articulation,
    device: str
) -> torch.Tensor:

    name_to_idx = {
        name: i
        for i, name in enumerate(
            robot.joint_names
        )
    }


    missing = [
        j
        for j in _ARM_JOINT_ORDER
        if j not in name_to_idx
    ]


    if missing:

        raise ValueError(
            f"Juntas del brazo no encontradas: {missing}\n"
            f"Juntas disponibles: {robot.joint_names}"
        )


    return torch.tensor(

        [
            name_to_idx[j]
            for j in _ARM_JOINT_ORDER
        ],

        device=device,

        dtype=torch.long

    )



def get_gripper_joint_indices(
    robot: Articulation,
    device: str
) -> torch.Tensor:

    name_to_idx = {
        name: i
        for i, name in enumerate(
            robot.joint_names
        )
    }


    indices = [

        i

        for name, i in name_to_idx.items()

        if _GRIPPER_PATTERN in name

    ]


    if not indices:

        raise ValueError(
            f"No se encontraron juntas de gripper "
            f"con patrón '{_GRIPPER_PATTERN}'"
        )


    return torch.tensor(

        sorted(indices),

        device=device,

        dtype=torch.long

    )
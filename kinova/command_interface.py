from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np
from numpy.typing import NDArray


class KinovaCommand:
    """Establish an interface for commands that can be sent to the robot."""


@dataclass(frozen=True)
class JointTrajectoryCommand(KinovaCommand):
    """Command to follow a joint trajectory."""
    traj: List[NDArray[np.float64]]

    def __init__(self, traj):
        object.__setattr__(self, "traj", [np.asarray(x, dtype=np.float64) for x in traj])
        self.__post_init__()

    def __post_init__(self):
        num_dof = 7
        assert all(x.shape == (num_dof,) for x in self.traj)


@dataclass(frozen=True)
class JointCommand(KinovaCommand):
    """Command to set the joint positions."""
    pos: NDArray[np.float64]

    def __init__(self, pos):
        object.__setattr__(self, "pos", np.asarray(pos, dtype=np.float64))
        self.__post_init__()

    def __post_init__(self):
        num_dof = 7
        assert self.pos.shape == (num_dof,)


@dataclass(frozen=True)
class CartesianCommand(KinovaCommand):
    """Command to set the cartesian pose."""
    pos: NDArray[np.float64]
    quat: NDArray[np.float64]

    def __init__(self, pos, quat):
        object.__setattr__(self, "pos", np.asarray(pos, dtype=np.float64))
        object.__setattr__(self, "quat", np.asarray(quat, dtype=np.float64))
        self.__post_init__()

    def __post_init__(self):
        assert self.pos.shape == (3,)
        assert self.quat.shape == (4,)


@dataclass(frozen=True)
class CartesianVelocityCommand(KinovaCommand):
    """Command to set the cartesian velocity."""
    pos: NDArray[np.float64]
    theta: NDArray[np.float64]

    def __init__(self, pos, theta):
        object.__setattr__(self, "pos", np.asarray(pos, dtype=np.float64))
        object.__setattr__(self, "theta", np.asarray(theta, dtype=np.float64))
        self.__post_init__()

    def __post_init__(self):
        assert self.pos.shape == (3,)
        assert self.theta.shape == (3,)


@dataclass(frozen=True)
class JointVelocityCommand(KinovaCommand):
    """Command to set the joint velocity."""
    joint_velocity: NDArray[np.float64]

    def __init__(self, joint_velocity):
        object.__setattr__(self, "joint_velocity", np.asarray(joint_velocity, dtype=np.float64))
        self.__post_init__()

    def __post_init__(self):
        assert self.joint_velocity.shape == (7,)


class OpenGripperCommand(KinovaCommand):
    """Command to open the gripper."""


class CloseGripperCommand(KinovaCommand):
    """Command to close the gripper."""

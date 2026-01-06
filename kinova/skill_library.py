#!/usr/bin/env python3

import os
import sys
import rospy
import numpy as np
import time


sys.path.append("/home/rss/embod-env-aware-caregiving-robots/robot")
sys.path.append("/home/rss/embod-env-aware-caregiving-robots/examples")

from arm_client import ArmInterfaceClient
from command_interface import CartesianCommand, JointCommand, OpenGripperCommand, CloseGripperCommand, CartesianVelocityCommand, JointVelocityCommand


class SkillLibrary:
    def __init__(self, arm_client):
        self.arm_client = arm_client

    def tighten_base(self):
        joint_velocity = np.array([0.0, 0, 0, 0, 0, 0.0, -0.1])
        self.arm_client.execute_command(JointVelocityCommand(joint_velocity))
        time.sleep(6)
        joint_velocity = np.array([0,0,0,0,0,0,0])
        self.arm_client.execute_command(JointVelocityCommand(joint_velocity))

    def loosen_base(self):
        joint_velocity = np.array([0.0, 0, 0, 0, 0, 0.0, 0.1])
        self.arm_client.execute_command(JointVelocityCommand(joint_velocity))
        time.sleep(6)
        joint_velocity = np.array([0,0,0,0,0,0,0])
        self.arm_client.execute_command(JointVelocityCommand(joint_velocity))


if __name__ == '__main__':

    print("⏳ Initializing modified arm client...")
    
    # Register and connect
    arm_client = ArmInterfaceClient()
    joint_velocity = np.array([0.0, 0, 0, 0, 0, 0.0, -0.1])
    arm_client.execute_command(JointVelocityCommand(joint_velocity))

    time.sleep(8)

    joint_velocity = np.array([0,0,0,0,0,0,0])
    arm_client.execute_command(JointVelocityCommand(joint_velocity))
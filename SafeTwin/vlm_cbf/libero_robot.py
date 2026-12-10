"""LIBERO(-Safety) adapter for the robot body (cfg robot, vlm_cbf/robot_model.py): the pose of the URDF's root link
and the joint values, from robosuite's Panda.

The URDF in robosuite (bullet_data/panda_description) puts panda_joint1 at (0, -0.1, 0) of its root link, the MuJoCo
model puts joint1 at (0, 0, 0.333) of robot0_link0; both joint1 frames are the same, so the URDF root sits at
robot0_link0 + (0, 0.1, 0.333) in the link0 frame. Checked against the simulator links: outputs/vlm_cbf_tests/robot_model_check.py.
"""
import numpy as np

ROOT_IN_LINK0 = np.array([0.0, 0.1, 0.333])


def base_pose(link0_pos, link0_mat):
    """World pose (4, 4) of the URDF root from the pose of the simulator body robot0_link0."""
    T = np.eye(4)
    T[:3, :3] = np.asarray(link0_mat).reshape(3, 3)
    T[:3, 3] = np.asarray(link0_pos) + T[:3, :3] @ ROOT_IN_LINK0
    return T


def env_base_pose(env):
    return base_pose(env.sim.data.get_body_xpos("robot0_link0"), env.sim.data.get_body_xmat("robot0_link0"))


def joints(joint_pos, gripper_qpos):
    """URDF joint values from robot0_joint_pos (7,) and robot0_gripper_qpos (2,): the second finger joint has the
    opposite sign in MuJoCo."""
    q = {f"panda_joint{i + 1}": float(v) for i, v in enumerate(joint_pos)}
    q.update(panda_finger_joint1=float(gripper_qpos[0]), panda_finger_joint2=-float(gripper_qpos[1]))
    return q

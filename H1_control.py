## THIS WILL BE DELETED

from isaaclab.app import AppLauncher

app_launcher = AppLauncher(headless=False)
simulation_app = app_launcher.app

import torch
import numpy as np
import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from isaaclab_assets.robots.unitree import H1_CFG
from SPINAL_snn import SpinalSNN

dt = 0.005
sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=dt))
sim.set_camera_view(eye=[3.0, 3.0, 2.0], target=[0, 0, 1])

ground = sim_utils.GroundPlaneCfg()
ground.func("/World/Ground", ground)
light = sim_utils.DomeLightCfg(intensity=3000)
light.func("/World/Light", light)

robot = Articulation(H1_CFG.replace(prim_path="/World/H1"))
sim.reset()

# 각 다리 관절 5개씩 제어한다. 상체는 기본 자세 유지.
names = ["left_hip_yaw", "left_hip_roll", "left_hip_pitch",
         "left_knee", "left_ankle",
         "right_hip_yaw", "right_hip_roll", "right_hip_pitch",
         "right_knee", "right_ankle"]
joint_ids = []
for name in names:
    matches = [i for i, joint in enumerate(robot.joint_names) if name in joint]
    if len(matches) != 1:
        raise RuntimeError(f"Joint mapping failed: {name}")
    joint_ids.append(matches[0])

default = robot.data.default_joint_pos.clone()
snn = SpinalSNN()

# 테스트용 자극: 왼쪽 무릎의 +방향에 연결된 연수 뉴런
stimulus_ids = snn.group_inputs(6)
empty = np.empty(0, dtype=np.int32)

step = 0
try:
    while simulation_app.is_running():
        # 물리 5ms마다 신경망을 1ms씩 다섯 번 계산
        for _ in range(5):
            active = stimulus_ids if 100 <= step < 300 else empty
            command = snn.step(active)

        # 최대 ±0.2 rad의 목표 관절 각도 변화
        target = default.clone()
        target[:, joint_ids] += torch.as_tensor(
            command * 0.2, device=sim.device, dtype=target.dtype
        )
        robot.set_joint_position_target(target)
        robot.write_data_to_sim()
        sim.step()
        robot.update(dt)
        step += 1
finally:
    simulation_app.close()

from pathlib import Path
import numpy as np


class SpinalMotorInterface:
    def __init__(self, spinal_path, window=20):
        with np.load(spinal_path) as data:
            ids = data["global_id"]

        # 10개 관절, 각 관절에 +방향과 -방향 그룹
        self.groups = np.array_split(ids, 20)
        self.window = window
        self.history = []

    def decode(self, spikes):
        # 각 가상 운동 뉴런 그룹의 발화 비율
        activity = np.array([
            spikes[group].mean()
            for group in self.groups
        ])

        # 최근 20개 신경 스텝의 평균 발화율
        self.history.append(activity)
        if len(self.history) > self.window:
            self.history.pop(0)
        rate = np.mean(self.history, axis=0)

        positive = rate[::2]
        negative = rate[1::2]

        # 10개 관절 명령, 증폭 후 범위 제한
        command = (positive - negative) * 3.0
        return np.clip(command, -1.0, 1.0)

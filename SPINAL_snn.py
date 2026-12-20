from pathlib import Path
import numpy as np

from NEUROENGINE_neuron_engine import NeuronEngine
from WHITEMATTER_white_matter_engine import WhiteMatterEngine
from SPINAL_motor_interface import SpinalMotorInterface

BASE = Path(__file__).resolve().parent


class SpinalSNN:
    def __init__(self):
        self.brain = NeuronEngine(BASE / "atlas_with_spinal.npz")
        self.white = WhiteMatterEngine(
            BASE / "connections_with_spinal.npz", self.brain.n
        )
        self.motor = SpinalMotorInterface(BASE / "spinal_motor.npz")
        self.current = np.zeros(self.brain.n, dtype=np.float32)

    def step(self, stimulus_ids, stimulus=2.0):
        self.brain.clear_current()
        self.brain.current += self.current
        self.brain.inject_current(stimulus_ids, stimulus)

        spikes = self.brain.step(dt=1.0)
        self.current = self.white.step(spikes)

        return self.motor.decode(spikes)

    def group_inputs(self, group):
        # 해당 출력 그룹으로 연결되는 연수 뉴런 찾기
        targets = self.motor.groups[group]
        return np.unique(self.white.source[np.isin(self.white.target, targets)])


if __name__ == "__main__":
    snn = SpinalSNN()
    stimulus_ids = snn.group_inputs(0)

    # 200ms 동안 첫 번째 그룹을 자극하는 테스트
    for t in range(200):
        command = snn.step(stimulus_ids)
        if t % 20 == 0:
            print(t, "ms:", np.round(command, 3))
    print("Spinal spikes:", snn.brain.spike_count[-1000:].sum())

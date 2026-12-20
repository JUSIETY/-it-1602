import numpy as np


class NeuronEngine:
    def __init__(self, atlas_path):
        with np.load(atlas_path) as atlas:
            self.xyz_mm = atlas["xyz_mm"]          # 각각의 뉴런 3D 좌표 (mm)
            self.global_id = atlas["global_id"]    # 각각의 뉴런 고유 ID
            self.region_id = atlas["region_id"]    # 각각의 뉴런이 속한 뇌 영역 ID

        self.n = len(self.global_id)           # 전체 뉴런 개수

        self.v_rest = -70.0                   # 휴지 전위 (mV)
        self.v_reset = -75.0                  # 발화 직후 초기화할 전위 (mV)
        self.v_threshold = -55.0              # 발화하기 위한 역치 전위 (mV)
        self.tau = 20.0                       # 막 시간 상수 (ms)
        self.resistance = 100.0               # 막 저항 (MΩ)

        self.v = np.full(self.n, self.v_rest, dtype=np.float32)  # 모든 뉴런의 현재 막전위를 휴지 전위로 초기화
        self.current = np.zeros(self.n, dtype=np.float32)       # 각각의 뉴런에 들어오는 입력 전류 (nA)
        self.spike = np.zeros(self.n, dtype=bool)                # 각각의 뉴런의 발화 여부 (True / False)
        self.spike_count = np.zeros(self.n, dtype=np.uint32)    # 각각의 뉴런의 누적 발화 횟수
        # 발화 후 2ms 동안 막전위 변화와 재발화를 막는다.
        self.refractory_duration = 2.0  # ms
        self.refractory = np.zeros(self.n, dtype=np.float32)
        self.time = 0.0

    def inject_current(self, indices, current):
        self.current[indices] += current

    def clear_current(self):
        self.current.fill(0)

    def step(self, dt=1.0):
        # LIF: 휴지전위로 되돌아가는 현상 + 입력 전류
        dv = (self.v_rest - self.v + self.resistance * self.current) * (dt / self.tau)
        active = self.refractory <= 0
        self.v[active] += dv[active]

        # 매 스텝마다 남은 불응기 감소
        self.refractory = np.maximum(self.refractory - dt, 0)

        # 역치 이상이면 스파이크 발생
        self.spike = (self.v >= self.v_threshold) & active
        self.spike_count[self.spike] += 1

        # 발화한 뉴런의 막전위 초기화
        self.v[self.spike] = self.v_reset
        self.refractory[self.spike] = self.refractory_duration
        self.time += dt

        return self.spike

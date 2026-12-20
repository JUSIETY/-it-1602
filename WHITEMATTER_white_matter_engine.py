from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree


BASE = Path(__file__).resolve().parent


def build_connections(atlas_path, mesh_path, output_path, count=4000, velocity=5.0):
    # velocity: mm/ms (= m/s). 모든 연결에서 일정하게 설정.
    with np.load(atlas_path) as atlas:
        xyz = atlas["xyz_mm"]

    tree = cKDTree(xyz)
    rng = np.random.default_rng(42)
    all_source = []
    all_target = []
    all_delay = []

    with np.load(mesh_path) as mesh:
        names = mesh["names"]
        if len(names) == 0:
            raise ValueError("No meshes")
        for i, name in enumerate(names):
            vertices = mesh[f"vertices_{i}"]
            # 백질 mesh 정점 2개를 골라 각각 가장 가까운 뉴런을 연결
            n = count // len(names) + (i < count % len(names))
            if n == 0 or len(vertices) == 0:
                continue

            a = vertices[rng.integers(len(vertices), size=n)]
            b = vertices[rng.integers(len(vertices), size=n)]
            d1, source = tree.query(a)
            d2, target = tree.query(b)

            # 점과 점 사이의 직선거리로 길이를 근사
            length = d1 + np.linalg.norm(b - a, axis=1) + d2
            delay = length / velocity

            valid = source != target
            all_source.append(source[valid])
            all_target.append(target[valid])
            all_delay.append(delay[valid])
            print(name, "connections:", valid.sum())

    source = np.concatenate(all_source).astype(np.int32)
    target = np.concatenate(all_target).astype(np.int32)
    delay = np.concatenate(all_delay).astype(np.float32)

    # 같은 뉴런 쌍의 중복 연결 제거
    pairs = np.column_stack((source, target))
    _, indices = np.unique(pairs, axis=0, return_index=True)
    indices.sort()

    np.savez_compressed(output_path,
        source=source[indices],
        target=target[indices],
        delay=delay[indices]
    )
    print("Saved connections:", len(indices))


class WhiteMatterEngine:
    def __init__(self, connection_path, neuron_count, dt=1.0):
        with np.load(connection_path) as data:
            self.source = data["source"]
            self.target = data["target"]
            self.delay = data["delay"]

        self.n = neuron_count
        self.dt = dt
        # ms 단위 지연을 simulation step 정수로 변환
        self.delay_steps = np.maximum(1, np.ceil(self.delay / dt)).astype(int)

        self.tick = 0
        self.pending = {}

    def step(self, spikes):
        # 이번 스텝 말에 발화한 뉴런의 신호를 예약
        self.tick += 1
        fired_edges = np.flatnonzero(spikes[self.source])

        for edge in fired_edges:
            arrival = self.tick + int(self.delay_steps[edge])
            target = int(self.target[edge])

            if arrival not in self.pending:
                self.pending[arrival] = []
            self.pending[arrival].append(target)

        # 예약된 딜레이가 끝난 신호만 입력 전류로 반환
        current = np.zeros(self.n, dtype=np.float32)
        targets = self.pending.pop(self.tick, [])
        for target in targets:
            current[target] += 1.0

        return current


if __name__ == "__main__":
    build_connections(
        BASE / "generated_positions.npz",
        BASE / "white_matter_mesh.npz",
        BASE / "white_matter_connections.npz"
    )

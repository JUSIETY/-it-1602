from pathlib import Path
import argparse
import json
import numpy as np

BASE = Path(__file__).resolve().parent
N_SPINAL = 1000
N_GROUPS = 20


def extract_spinal(source_path):
    # 원본 백질 NPZ에서 척수만 꺼내고 뇌 Atlas 좌표에 맞춘다.
    with np.load(source_path) as old, np.load(BASE / "white_matter_mesh.npz") as brain:
        name = "White matter of telencephalon.l"
        i = list(old["names"]).index(name)
        j = list(brain["names"]).index(name)

        # 같은 좌측 백질의 대응 정점으로 좌표 이동량 계산
        offset = np.median(brain[f"vertices_{j}"] - old[f"vertices_{i}"], axis=0)

        i = list(old["names"]).index("White matter of spinal cord")
        vertices = old[f"vertices_{i}"] + offset
        triangles = old[f"triangles_{i}"]

    np.savez_compressed(BASE / "spinal_cord_mesh.npz",
                        vertices=vertices, triangles=triangles)


def build_spinal():
    rng = np.random.default_rng(42)

    with np.load(BASE / "generated_positions.npz") as atlas:
        xyz = atlas["xyz_mm"]
        global_id = atlas["global_id"]
        region_id = atlas["region_id"]

    # 기존 global_id와 배열 인덱스가 동일해야 한다.
    assert np.array_equal(global_id, np.arange(len(xyz)))

    # 척수 백질 mesh 표면에 가상 운동 뉴런 배치
    with np.load(BASE / "spinal_cord_mesh.npz") as mesh:
        triangles = mesh["vertices"][mesh["triangles"]]
    a = triangles[:, 1] - triangles[:, 0]
    b = triangles[:, 2] - triangles[:, 0]
    areas = np.linalg.norm(np.cross(a, b), axis=1) / 2
    probabilities = areas / areas.sum()
    chosen = rng.choice(len(triangles), N_SPINAL, p=probabilities)
    weights = rng.dirichlet([1, 1, 1], size=N_SPINAL)

    spinal_xyz = np.einsum("ni,nij->nj", weights, triangles[chosen]).astype(np.float32)

    # 20개 그룹, 각 그룹 50개. 기존 뉴런 ID는 그대로 유지.
    spinal_ids = np.arange(len(xyz), len(xyz) + N_SPINAL, dtype=np.int32)
    group_ids = np.repeat(np.arange(N_GROUPS), N_SPINAL // N_GROUPS)
    spinal_region = int(region_id.max()) + 1

    np.savez_compressed(BASE / "spinal_motor.npz",
        xyz_mm=spinal_xyz,
        global_id=spinal_ids,
        motor_group_id=group_ids
    )

    # 원본 Atlas 파일은 재작성하지 않는다.
    np.savez_compressed(BASE / "atlas_with_spinal.npz",
        xyz_mm=np.concatenate([xyz, spinal_xyz]),
        global_id=np.concatenate([global_id, spinal_ids]),
        region_id=np.concatenate([region_id, np.full(N_SPINAL, spinal_region, dtype=np.int32)])
    )

    # 연수에서 척수 출력 뉴런으로 간단한 전달 연결 생성
    with open(BASE / "regions.json", encoding="utf-8") as f:
        metadata = json.load(f)
        regions = metadata["regions"]

    medulla_regions = [
        r["region_id"] for r in regions
        if "medulla oblongata" in r["name"].lower()
    ]
    medulla_ids = np.flatnonzero(np.isin(region_id, medulla_regions))
    if len(medulla_ids) == 0:
        raise ValueError("No medulla neurons")

    # 각 척수 뉴런에 연수 뉴런 4개를 연결한다.
    source = rng.choice(medulla_ids, size=N_SPINAL * 4)
    target = np.repeat(spinal_ids, 4)
    distance = np.linalg.norm(xyz[source] - spinal_xyz[target - len(xyz)], axis=1)
    delay = distance / 5.0  # mm/ms

    with np.load(BASE / "white_matter_connections.npz") as old:
        np.savez_compressed(BASE / "connections_with_spinal.npz",
            source=np.concatenate([old["source"], source]).astype(np.int32),
            target=np.concatenate([old["target"], target]).astype(np.int32),
            delay=np.concatenate([old["delay"], delay]).astype(np.float32)
        )

    # 가상 출력 그룹을 별도 metadata에 표시
    metadata["regions"].append({
        "region_id": spinal_region,
        "name": "Spinal motor output (virtual)",
        "type": "virtual_motor_output",
        "neuron_count": N_SPINAL,
        "global_id_start": int(spinal_ids[0]),
        "global_id_end": int(spinal_ids[-1])
    })
    metadata["neuron_count"] = len(xyz) + N_SPINAL
    metadata["region_count"] += 1
    with open(BASE / "regions_with_spinal.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4, ensure_ascii=False)

    print("Spinal region ID:", spinal_region)
    print("Spinal motor neurons:", len(spinal_ids))
    print("Medulla - spinal connections:", len(source))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=BASE.parent / "white_matter.npz")
    args = parser.parse_args()
    if args.source.exists():
        extract_spinal(args.source)
    elif not (BASE / "spinal_cord_mesh.npz").exists():
        raise FileNotFoundError("Original white_matter.npz is required")
    build_spinal()

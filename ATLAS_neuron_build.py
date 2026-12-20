import bpy
import bmesh
import numpy as np
import json

from pathlib import Path
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from scipy.stats import qmc

BASE = Path(__file__).resolve().parent
INPUT = BASE / "Z-Anatomy_WholeBrain.blend"
if not INPUT.exists():
    INPUT = BASE.parent / "Z-Anatomy_WholeBrain.blend"

OUTPUT = BASE / "generated_positions.npz"
REGION_OUTPUT = BASE / "regions.json"

N_NEURONS = 100000

SEED = 42
START_ID = 0
BATCH_SIZE = 16384
MAX_BATCHES = 2000
UNIT_SCALE = 1000.0  # 블렌데 단위 mm 면 1로 바꾸셈

# 대뇌피질 두께 (mm)
CORTEX_THICKNESS = 2.5

EPSILON = 0.001  # mm


# REGION CLASSIFICATION

CORTEX_KEYWORDS = [
    "cortex",
    "cortical",
    "gyrus",
    "gyri",
    "frontal lobe",
    "parietal lobe",
    "temporal lobe",
    "occipital lobe",
    "insula",
    "cingulate"
]

NUCLEUS_KEYWORDS = [
    "hippocampus",
    "amygdala",
    "caudate",
    "putamen",
    "globus pallidus",
    "accumbens",
    "claustrum",
    "thalamus",
    "hypothalamus",
    "habenula",
    "geniculate",
    "substantia nigra",
    "red nucleus",
    "colliculus",
    "colliculi",
    "cerebell",
    "vermis",
    "midbrain",
    "pons",
    "medulla oblongata",
    "reticular formation",
    "olfactory bulb"
]

EXCLUDE_KEYWORDS = [
    "white matter",
    "substantia alba",
    "corpus callosum",
    "internal capsule",
    "external capsule",
    "corona radiata",
    "centrum semiovale",
    "commissure",
    "fornix",
    "arbor vitae",
    "peduncle",
    "ventricle",
    "ventricular",
    "choroid plexus",
    "aqueduct",
    "pineal",
    "pituitary",
    "olfactory tract",
    "sulcus",
    "sulci"
]


def normalize(name):

    return name.lower().replace(
        "_", " "
    ).replace("-", " ")


def classify_region(name):

    name = normalize(name)

    if any(k in name for k in EXCLUDE_KEYWORDS):
        return None

    if any(k in name for k in CORTEX_KEYWORDS):
        return "cortex"

    if any(k in name for k in NUCLEUS_KEYWORDS):
        return "volume"

    return None

bpy.ops.wm.open_mainfile(
    filepath=str(INPUT)
)

bpy.context.view_layer.update()

def get_obj(obj):
    return obj.name

objects = sorted(
    [
        obj for obj in bpy.data.objects
        if obj.type == "MESH"
    ],
    key=get_obj
)

print("Total mesh objects:", len(objects))


# 구멍 메움

def repair_mesh(obj):

    bm = bmesh.new()

    depsgraph = bpy.context.evaluated_depsgraph_get()
    evaluated = obj.evaluated_get(depsgraph)
    mesh = evaluated.to_mesh()

    try:
        bm.from_mesh(mesh)
    finally:
        evaluated.to_mesh_clear()

    # 변환 할껀데 @ 행렬곱셈임 
    for v in bm.verts:

        v.co = (
            obj.matrix_world @ v.co
        ) * UNIT_SCALE

    # 중복점 제거
    bmesh.ops.remove_doubles(
        bm,
        verts=list(bm.verts),
        dist=0.0001
    )

    boundary = [
        e for e in bm.edges
        if e.is_boundary
    ]

    print(
        f"{obj.name}: "
        f"Boundary edges = {len(boundary)}"
    )

    if boundary: #  구멍 있나??

        bmesh.ops.holes_fill(
            bm,
            edges=boundary,
            sides=0
        )

    bmesh.ops.triangulate(
        bm,
        faces=list(bm.faces)
    )

    # 법선 재계산
    bmesh.ops.recalc_face_normals(
        bm,
        faces=list(bm.faces)
    )

    bm.normal_update()


    # 혼자 뻗어있거나 중복됬거나 암튼 판정 방해되는거 삭제

    invalid_edges = [
        e for e in bm.edges
        if not e.is_manifold
    ]

    if invalid_edges:

        bm.free()

        raise RuntimeError(
            f"{obj.name}: Non-manifold mesh"
        )

    return bm


# bvh 레이 캐스팅 할때 쓸꺼임ㅇㅇ

def create_geometry(obj):

    bm = repair_mesh(obj)

    try:

        vertices = np.array([
            tuple(v.co)
            for v in bm.verts
        ], dtype=np.float64)

        if len(vertices) == 0:
            raise RuntimeError("Empty mesh")

        minimum = vertices.min(axis=0)
        maximum = vertices.max(axis=0)

        volume = bm.calc_volume(
            signed=False
        )

        area = sum(
            f.calc_area()
            for f in bm.faces
        )

        if volume <= 0:
            raise RuntimeError("Invalid volume")

        bvh = BVHTree.FromBMesh(bm)

    finally:

        bm.free()

    return {
        "bvh": bvh,
        "minimum": minimum,
        "maximum": maximum,
        "volume": volume,
        "area": area
    }


# 레이 캐스팅 광선 애매하게 지정 (xyz 축으로 하면 경계면에서 잘못 판정될 수 있음)

RAY_DIRECTIONS = [
    Vector((1.0, 0.371, 0.173)).normalized(),
    Vector((0.217, 1.0, 0.419)).normalized(),
    Vector((0.313, 0.127, 1.0)).normalized()
]


def ray_inside(bvh, point, direction):

    origin = Vector(point)
    direction = direction.normalized()

    intersections = 0

    for _ in range(10000):

        location, normal, index, distance = (
            bvh.ray_cast(origin, direction)
        )

        if location is None:
            return intersections % 2 == 1

        # 시작점 근처에서 반복 충돌하는 경우
        if distance <= EPSILON:

            origin += direction * (EPSILON * 10)

            continue

        intersections += 1

        # 충돌 표면을 확실하게 통과
        origin = location + direction * EPSILON

    return None


def is_inside(bvh, point):

    results = []

    for direction in RAY_DIRECTIONS:

        result = ray_inside(
            bvh,
            point,
            direction
        )

        if result is not None:
            results.append(result)

    if len(results) < 2:
        return False

    return sum(results) > len(results) / 2


# 피질 리본 핀다음 포인트 박기

def is_cortical_ribbon(bvh, point):

    if not is_inside(bvh, point):
        return False

    location, normal, index, distance = (
        bvh.find_nearest(Vector(point))
    )

    if location is None:
        return False

    return distance <= CORTEX_THICKNESS


# 지역 준비

regions = []

for obj in objects:

    region_type = classify_region(obj.name)

    if region_type is None:
        continue

    print(f"\nPreparing: {obj.name}")

    try:

        geometry = create_geometry(obj)

    except RuntimeError as error:

        print("SKIPPED:", error)
        continue

    region = {
        "id": len(regions),
        "name": obj.name,
        "type": region_type,
        **geometry
    }

    regions.append(region)


if not regions:

    raise RuntimeError(
        "No valid brain regions found"
    )


# 뉴런 소볼로 배치

effective_volumes = []

for region in regions:

    if region["type"] == "cortex":

        # 피질 부피 근사 = 표면적 × 두께
        volume = min(
            region["area"] * CORTEX_THICKNESS,
            region["volume"]
        )

    else:

        volume = region["volume"]

    effective_volumes.append(volume)


volumes = np.array(
    effective_volumes,
    dtype=np.float64
)

probabilities = volumes / volumes.sum()

expected = probabilities * N_NEURONS

counts = np.floor(expected).astype(np.int64)

# 소수점 때문에 부족한 뉴런 수 보정
remaining = N_NEURONS - counts.sum()

fractions = expected - counts

indices = np.argsort(-fractions)

counts[indices[:remaining]] += 1

assert counts.sum() == N_NEURONS


for region, count in zip(regions, counts):

    region["count"] = int(count)

    print(
        region["id"],
        region["name"],
        region["type"],
        region["count"]
    )


# 샘플링

def sample_region(region):

    count = region["count"]

    if count == 0:

        return np.empty(
            (0, 3),
            dtype=np.float32
        )

    sampler = qmc.Sobol(
        d=3,
        scramble=True,
        seed=SEED + region["id"]
    )

    minimum = region["minimum"]
    maximum = region["maximum"]

    scale = maximum - minimum

    bvh = region["bvh"]

    positions = []

    total = 0
    batches = 0

    while total < count:

        # Sobol 후보 생성
        points = sampler.random(BATCH_SIZE)

        # Bounding Box 내부로 변환
        candidates = minimum + points * scale

        # 영역별 내부 판정
        if region["type"] == "cortex":

            inside = np.array([
                is_cortical_ribbon(bvh, p)
                for p in candidates
            ], dtype=bool)

        else:

            inside = np.array([
                is_inside(bvh, p)
                for p in candidates
            ], dtype=bool)

        # 내부 후보만 선택
        accepted = candidates[inside]

        remaining = count - total

        accepted = accepted[:remaining]

        if len(accepted) > 0:

            positions.append(accepted)

            total += len(accepted)

        batches += 1

        print(
            f"{region['name']}: "
            f"{total:,}/{count:,}"
        )

        if batches >= MAX_BATCHES and total < count:

            raise RuntimeError(
                f"Sampling failed: {region['name']}"
            )

    return np.concatenate(
        positions,
        axis=0
    ).astype(np.float32)


# 뉴런 생성

all_positions = []
all_region_ids = []

region_metadata = []

offset = START_ID

for region in regions:

    count = region["count"]

    if count == 0:
        continue

    print("\nGenerating:", region["name"])

    positions = sample_region(region)

    region_ids = np.full(
        count,
        region["id"],
        dtype=np.int32
    )

    all_positions.append(positions)
    all_region_ids.append(region_ids)

    region_metadata.append({

        "region_id": region["id"],

        "name": region["name"],

        "type": region["type"],

        "neuron_count": count,

        "volume_mm3": region["volume"],

        "global_id_start": offset,

        "global_id_end": offset + count - 1

    })

    offset += count


# 지역 쪼게기
xyz_mm = np.concatenate(
    all_positions,
    axis=0
)

region_id = np.concatenate(
    all_region_ids,
    axis=0
)

global_id = np.arange(
    START_ID,
    START_ID + len(xyz_mm),
    dtype=np.int32
)


# 검증함

assert xyz_mm.shape == (N_NEURONS, 3)

assert region_id.shape == (N_NEURONS,)

assert global_id.shape == (N_NEURONS,)

assert np.isfinite(xyz_mm).all()

assert len(np.unique(global_id)) == N_NEURONS


# 저장

np.savez_compressed(

    OUTPUT,

    xyz_mm=xyz_mm,

    region_id=region_id,

    global_id=global_id

)


# 메타데이터
with open(
    REGION_OUTPUT,
    "w",
    encoding="utf-8"
) as f:

    json.dump(

        {
            "neuron_count": N_NEURONS,
            "region_count": len(regions),
            "coordinate_unit": "mm",
            "seed": SEED,
            "cortex_thickness_mm": CORTEX_THICKNESS,
            "regions": region_metadata
        },

        f,

        indent=4,

        ensure_ascii=False

    )



print("=" * 50)

print("ANATOMICAL ATLAS COMPLETE")

print("Total neurons:", len(xyz_mm))
print("Total regions:", len(regions))

print("xyz_mm:", xyz_mm.shape)
print("region_id:", region_id.shape)
print("global_id:", global_id.shape)

print("NPZ:", OUTPUT)
print("JSON:", REGION_OUTPUT)

print("=" * 50)
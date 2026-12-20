import bpy
from mathutils import Vector

INPUT = r"C:\Users\dream\Desktop\Z-Anatomy_Inorganic_FullSystem - 복사본 - 복사본.blend"
OUTPUT = r"C:\Users\dream\Desktop\stem 발표\Z-Anatomy_WholeBrain.blend"

# 원본 파일 불러오기
bpy.ops.wm.open_mainfile(filepath=INPUT)

# 보존할 해부학적 구조
KEEP_KEYWORDS = [
    # 전뇌
    "brain",
    "encephalon",
    "cerebrum",
    "cerebral",
    "telencephalon",
    "diencephalon",

    # 회백질 및 백질 - 대뇌피질 pfc 는 bfs 알고리즘 씀. 백질 사용함
    "white matter",
    "gray matter",
    "grey matter",
    "substantia alba",
    "substantia grisea",
    "corpus callosum",
    "internal capsule",
    "external capsule",
    "corona radiata",
    "centrum semiovale",
    "commissure",
    "fornix",

    # 대뇌피질 - pfc 는 bfs 알고리즘 씀
    "cortex",
    "cortical",
    "gyrus",
    "gyri",
    "sulcus",
    "sulci",
    "frontal lobe",
    "parietal lobe",
    "temporal lobe",
    "occipital lobe",
    "insula",
    "cingulate",

    # 변연계 - 해마 bfs 알고리즘 쓴 유사 pfc 에서 여기로 저장함
    "hippocampus",
    "hippocampal",
    "amygdala",
    "amygdaloid",
    "dentate",
    "subiculum",
    "mammillary",

    # 기저핵
    "basal ganglia",
    "basal nuclei",
    "caudate",
    "putamen",
    "globus pallidus",
    "striatum",
    "accumbens",
    "claustrum",

    # 간뇌
    "thalamus",
    "hypothalamus",
    "epithalamus",
    "subthalam",
    "habenula",
    "geniculate",

    # 소뇌
    "cerebell",
    "vermis",
    "arbor vitae",

    # 뇌간
    "brainstem",
    "brain stem",
    "midbrain",
    "mesencephalon",
    "pons",
    "medulla oblongata",
    "substantia nigra",
    "red nucleus",
    "colliculus",
    "colliculi",
    "reticular formation",
    "peduncle",

    # 기타
    "ventricle",
    "ventricular",
    "choroid plexus",
    "cerebral aqueduct",
    "pineal",
    "pituitary",
    "olfactory bulb",
    "olfactory tract",
]

EXCLUDE_KEYWORDS = [
    "spinal cord",
    "spinal nerve",
    "skull",
    "cranium",
    "scalp",
    "dura mater",
    "arachnoid mater",
    "pia mater",
    "artery",
    "arteries",
    "vein",
    "venous",
    "sinus",
]

# normalize name
def normalize(name):
    return name.lower().replace("_", " ").replace("-", " ")

keep = []
remove = []

for obj in list(bpy.data.objects):

    if obj.type != "MESH":
        continue

    name = normalize(obj.name)

    included = any(k in name for k in KEEP_KEYWORDS)
    excluded = any(k in name for k in EXCLUDE_KEYWORDS)

    if included and not excluded:
        keep.append(obj)
    else:
        remove.append(obj)

if not keep:
    raise RuntimeError("No brain bro : brain_extract.py line 144")

# 분류 결과 기록
with open(OUTPUT + ".log.txt", "w", encoding="utf-8") as f:

    f.write("=== KEPT ===\n")
    for obj in keep:
        f.write(obj.name + "\n")

    f.write("\n=== REMOVED ===\n")
    for obj in remove:
        f.write(obj.name + "\n")

# 부모 관계 해제 (월드 좌표 유지)
for obj in keep:
    matrix = obj.matrix_world.copy()
    obj.parent = None
    obj.matrix_world = matrix


keep_names = {obj.name for obj in keep}

print("불필요한 오브젝트 제거 시작", flush=True)

delete_objects = [
    obj for obj in bpy.data.objects
    if obj.name not in keep_names
]

print(f"제거 대상: {len(delete_objects)}개", flush=True)

bpy.data.batch_remove(ids=delete_objects)

print("오브젝트 제거 완료", flush=True)

bpy.context.view_layer.update()

# Bound Box 생썽
points = []

for obj in keep:
    for corner in obj.bound_box:
        points.append(obj.matrix_world @ Vector(corner))

minimum = Vector((
    min(p.x for p in points),
    min(p.y for p in points),
    min(p.z for p in points)
))

maximum = Vector((
    max(p.x for p in points),
    max(p.y for p in points),
    max(p.z for p in points)
))

center = (minimum + maximum) / 2

# 원점 이동
for obj in keep:
    matrix = obj.matrix_world.copy()
    matrix.translation -= center
    obj.matrix_world = matrix

bpy.context.view_layer.update()

# 숨김 해제
for obj in keep:
    obj.hide_set(False)
    obj.hide_viewport = False
    obj.hide_render = False

# 고아 삭제
# bpy.data.orphans_purge(do_recursive=True)

bpy.ops.wm.save_as_mainfile(filepath=OUTPUT)

print("=" * 50)
print("전뇌 모델 추출 완료")
print(f"보존된 구조: {len(keep)}개")
print(f"제거된 구조: {len(remove)}개")
print(f"저장 위치: {OUTPUT}")
print("=" * 50)

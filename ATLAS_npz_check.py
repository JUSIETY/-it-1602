import numpy as np
from pathlib import Path

data = np.load(Path(__file__).resolve().parent / "generated_positions.npz")

for key in data.files:
    print(key, data[key].shape, data[key].dtype)

xyz = data["xyz_mm"]
ids = data["global_id"]
regions = data["region_id"]

print("좌표 범위:", xyz.min(axis=0), xyz.max(axis=0))
print("ID 중복:", len(ids) - len(np.unique(ids)))
print("NaN 존재:", np.isnan(xyz).any())

print("\n영역별 뉴런 수")
print(np.unique(regions, return_counts=True))

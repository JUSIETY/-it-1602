from pathlib import Path
import numpy as np
from NEUROENGINE_neuron_engine import NeuronEngine
from WHITEMATTER_white_matter_engine import WhiteMatterEngine

BASE = Path(__file__).resolve().parent
dt = 1.0
brain = NeuronEngine(BASE / "generated_positions.npz")
white = WhiteMatterEngine(BASE / "white_matter_connections.npz", brain.n, dt)
current = np.zeros(brain.n, dtype=np.float32)

# 연결을 가진 일부 뉴런에 외부 입력을 준다.
stimulated = np.unique(white.source)[:20]
for t in range(150):
    brain.clear_current()
    brain.current += current
    if t < 10:
        brain.inject_current(stimulated, 2.0)

    spikes = brain.step(dt)
    current = white.step(spikes)

    if spikes.any() or current.any():
        print("time:", brain.time, "spikes:", spikes.sum(),
              "delivered:", int(current.sum()))

print("total spikes:", brain.spike_count.sum())

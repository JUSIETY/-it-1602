"""Experimental cortex -> medulla -> spinal SNN with reward-modulated STDP."""
from pathlib import Path
import json
import numpy as np
import torch
from CORE_cuda import CudaSpinalSNN, SpinalSNN


class CorticalSpinalSNN(CudaSpinalSNN):
    def __init__(self, num_envs, device="cuda:0"):
        original = SpinalSNN()
        brain, white, motor = original.brain, original.white, original.motor
        self.device, self.num_envs = torch.device(device), num_envs
        self.total_neurons = brain.n
        self.v_rest, self.v_reset = brain.v_rest, brain.v_reset
        self.v_threshold, self.tau = brain.v_threshold, brain.tau
        self.resistance, self.refractory_duration = brain.resistance, brain.refractory_duration
        self.window = motor.window

        # Atlas에 일차 운동피질이 별도 표기되어 있지 않아 전두엽을 가상 입력 영역으로 사용한다.
        base = Path(__file__).resolve().parent.parent
        regions = json.loads((base / "regions_with_spinal.json").read_text(encoding="utf-8"))["regions"]
        frontal_regions = [r["region_id"] for r in regions if r["type"] == "cortex"
                           and any(x in r["name"] for x in ("Superior frontal gyrus", "Middle frontal gyrus"))]
        cortex_ids = np.flatnonzero(np.isin(brain.region_id, frontal_regions))
        medulla_groups = [original.group_inputs(i) for i in range(20)]
        rng = np.random.default_rng(42)
        medulla_targets = np.concatenate(medulla_groups)
        cortical_sources = rng.choice(cortex_ids, size=len(medulla_targets), replace=False)
        input_groups = np.split(cortical_sources, np.cumsum([len(g) for g in medulla_groups])[:-1])
        new_delay = np.maximum(1, np.ceil(np.linalg.norm(
            brain.xyz_mm[cortical_sources] - brain.xyz_mm[medulla_targets], axis=1) / 5.0)).astype(int)

        # 기존 연결은 삭제하지 않는다. 가상의 피질 -> 뇌간 연결을 추가한다.
        source = np.concatenate([white.source, cortical_sources])
        target = np.concatenate([white.target, medulla_targets])
        delay = np.maximum(1, np.ceil(np.concatenate([white.delay_steps, new_delay]) / 4.0)).astype(int)
        self.active_ids = np.unique(np.concatenate([source, target, *motor.groups]))
        n = len(self.active_ids)
        def indices(ids):
            return torch.as_tensor(np.searchsorted(self.active_ids, ids), dtype=torch.long, device=device)
        self.source, self.target = indices(source), indices(target)
        self.delay = torch.as_tensor(delay, dtype=torch.long, device=device)
        self.groups = [indices(g) for g in input_groups]
        self.motor_ids = indices(np.stack(motor.groups))
        self.cortical_ids = indices(cortical_sources)
        self.medulla_ids = indices(np.unique(medulla_targets))

        # 새 피질 -> 뇌간 연결과 기존 뇌간 -> 척수 연결만 학습한다.
        spine_mask = np.isin(target, np.concatenate(motor.groups))
        learn_mask = spine_mask | (np.arange(len(source)) >= len(white.source))
        learn_indices = np.flatnonzero(learn_mask)
        self.learn_edges = torch.as_tensor(learn_indices, dtype=torch.long, device=device)
        self.learn_target = self.target[self.learn_edges]
        self.learn_source_global = source[learn_indices]
        self.learn_target_global = target[learn_indices]
        self.base_weight = torch.ones(len(source), device=device)
        self.additional_weight = torch.zeros(len(learn_indices), device=device)
        self.weight = self.base_weight.clone()
        self.cortical_connections = len(cortical_sources)

        shape = (num_envs, n)
        self.v = torch.full(shape, self.v_rest, device=device)
        self.refractory = torch.zeros_like(self.v)
        self.current = torch.zeros_like(self.v)
        self.spike = torch.zeros(shape, dtype=torch.bool, device=device)
        self.spike_count = torch.zeros(shape, dtype=torch.int32, device=device)
        self.history_length = int(delay.max()) + 1
        self.spike_history = torch.zeros((self.history_length, *shape), dtype=torch.bool, device=device)
        self.motor_history = torch.zeros((self.window, num_envs, 20), device=device)
        self.history_count = torch.zeros((num_envs, 1), device=device)
        self.tick = 0

        # R-STDP: 이전 발화 기록과 보상에 따라 추가 가중치를 조금씩 변경한다.
        self.pre_trace = torch.zeros((num_envs, len(learn_indices)), device=device)
        self.post_trace = torch.zeros_like(self.pre_trace)
        self.eligibility = torch.zeros_like(self.pre_trace)
        self.previous_arrival = torch.zeros_like(self.pre_trace, dtype=torch.bool)
        self.reward_baseline = torch.zeros((), device=device)
        self.learning_rate = 0.005
        self.trace_decay = float(np.exp(-1.0 / 20.0))
        self.eligibility_decay = float(np.exp(-1.0 / 100.0))
        self.updates = 0

    def step(self, stimulus):
        # 기존 LIF 및 불응기 수식 유지.
        active = self.refractory <= 0
        dv = (self.v_rest - self.v + self.resistance * (self.current + stimulus)) / self.tau
        self.v += torch.where(active, dv, 0.0)
        self.refractory.sub_(1).clamp_(min=0)
        self.spike = (self.v >= self.v_threshold) & active
        self.spike_count += self.spike
        self.v.masked_fill_(self.spike, self.v_reset)
        self.refractory.masked_fill_(self.spike, self.refractory_duration)

        # STDP는 시냅스에 도착한 스파이크와 그 뒤의 발화를 비교한다.
        pre = self.previous_arrival.float()
        post = self.spike[:, self.learn_target].float()
        self.eligibility.mul_(self.eligibility_decay).add_(post * self.pre_trace - pre * self.post_trace)
        self.eligibility.clamp_(-2.0, 2.0)
        self.pre_trace.mul_(self.trace_decay).add_(pre)
        self.post_trace.mul_(self.trace_decay).add_(post)

        self.tick += 1
        self.spike_history[self.tick % self.history_length] = self.spike
        slots = (self.tick - self.delay) % self.history_length
        arrived = self.spike_history[slots, :, self.source].T
        self.previous_arrival = arrived[:, self.learn_edges]
        self.current.zero_()
        self.current.index_add_(1, self.target, arrived.float() * self.weight)

        activity = self.spike[:, self.motor_ids].float().mean(dim=2)
        self.motor_history[self.tick % self.window] = activity
        self.history_count.add_(1).clamp_(max=self.window)
        rate = self.motor_history.sum(dim=0) / self.history_count
        return ((rate[:, ::2] - rate[:, 1::2]) * 3).clamp(-1, 1)

    @torch.no_grad()
    def learn(self, reward, eligibility):
        # 이전 환경 step의 실제 보상과 이전 발화 기록을 함께 사용한다.
        advantage = (reward - self.reward_baseline).clamp(-1, 1)
        change = (advantage[:, None] * eligibility).mean(dim=0)
        self.additional_weight.add_(self.learning_rate * change).clamp_(-0.5, 0.5)
        self.weight[self.learn_edges] = self.base_weight[self.learn_edges] + self.additional_weight
        self.reward_baseline.mul_(0.99).add_(0.01 * reward.mean())
        self.updates += 1

    def reset(self, env_ids=None):
        super().reset(env_ids)
        ids = slice(None) if env_ids is None else env_ids
        self.pre_trace[ids] = 0
        self.post_trace[ids] = 0
        self.eligibility[ids] = 0
        self.previous_arrival[ids] = False

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, source=self.learn_source_global, target=self.learn_target_global,
                            additional_weight=self.additional_weight.cpu().numpy(), updates=self.updates)


def make_cortical_spinal_action(cfg, env):
    from isaaclab.envs.mdp.actions.joint_actions import JointPositionAction

    class CorticalSpinalAction(JointPositionAction):
        def __init__(self, cfg, env):
            super().__init__(cfg, env)
            self.snn = CorticalSpinalSNN(self.num_envs, self.device)
            self.steps = round(env.cfg.sim.dt * env.cfg.decimation * 1000)
            self.previous_eligibility = None
            self.weights_path = Path(env.cfg.log_dir or ".") / "snn_additional_weights.npz"
            print("CORE cortical connections:", self.snn.cortical_connections,
                  "plastic connections:", self.snn.additional_weight.numel())

        def process_actions(self, actions):
            if self.previous_eligibility is not None:
                self.snn.learn(env.reward_buf, self.previous_eligibility)
                if self.snn.updates % 10 == 0:
                    self.snn.save(self.weights_path)
                    print("SNN R-STDP updates:", self.snn.updates,
                          "max additional weight:", float(self.snn.additional_weight.abs().max()))
            commands = (self.snn.process(actions, self.steps) * 2.0).clamp(-1, 1)
            # 이후 환경이 초기화되어도 직전 보상과 대응되는 기록은 보존한다.
            self.previous_eligibility = self.snn.eligibility.clone()
            super().process_actions(commands)
            self._raw_actions[:] = actions

        def reset(self, env_ids=None):
            super().reset(env_ids)
            self.snn.reset(env_ids)

    return CorticalSpinalAction(cfg, env)

"""CUDA backend for the existing CORE spinal SNN. NCRC PPO is unchanged."""
from pathlib import Path
import sys
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from SPINAL_snn import SpinalSNN


class CudaSpinalSNN:
    def __init__(self, num_envs, device="cuda:0"):
        original = SpinalSNN()
        self.device = torch.device(device)
        self.num_envs = num_envs
        brain, white, motor = original.brain, original.white, original.motor
        self.total_neurons = brain.n
        self.v_rest, self.v_reset = brain.v_rest, brain.v_reset
        self.v_threshold, self.tau = brain.v_threshold, brain.tau
        self.resistance = brain.resistance
        self.refractory_duration = brain.refractory_duration
        self.window = motor.window

        # 기존 atlas ID 유지. 자극/연결이 전혀 없는 뉴런은 항상 휴지전위이다.
        self.active_ids = np.unique(np.concatenate([white.source, white.target, *motor.groups]))
        n = len(self.active_ids)
        def indices(ids):
            return torch.as_tensor(np.searchsorted(self.active_ids, ids), dtype=torch.long, device=device)

        self.source = indices(white.source)
        self.target = indices(white.target)
        self.delay = torch.as_tensor(white.delay_steps, dtype=torch.long, device=device)
        self.groups = [indices(original.group_inputs(i)) for i in range(20)]
        self.motor_ids = indices(np.stack(motor.groups))

        # 각 시뮬레이션 환경은 서로 독립적인 막전위와 전달 기록을 가진다.
        shape = (num_envs, n)
        self.v = torch.full(shape, self.v_rest, dtype=torch.float32, device=device)
        self.refractory = torch.zeros_like(self.v)
        self.current = torch.zeros_like(self.v)
        self.spike = torch.zeros(shape, dtype=torch.bool, device=device)
        self.spike_count = torch.zeros(shape, dtype=torch.int32, device=device)
        self.history_length = int(white.delay_steps.max()) + 1
        self.spike_history = torch.zeros((self.history_length, *shape), dtype=torch.bool, device=device)
        self.motor_history = torch.zeros((self.window, num_envs, 20), device=device)
        self.history_count = torch.zeros((num_envs, 1), device=device)
        self.tick = 0

    def stimulus(self, actions):
        # PPO의 10개 출력 -> 척수 입력 20개 그룹의 양/음 방향 자극
        actions = actions.clamp(-1, 1)
        current = torch.zeros_like(self.v)
        for i in range(10):
            current[:, self.groups[2*i]] += actions[:, i:i+1].clamp(min=0) * 3
            current[:, self.groups[2*i+1]] += (-actions[:, i:i+1]).clamp(min=0) * 3
        return current.clamp(0, 3)

    def step(self, stimulus):
        # NeuronEngine의 동일한 LIF 수식과 불응기 (dt=1ms)
        active = self.refractory <= 0
        dv = (self.v_rest - self.v + self.resistance * (self.current + stimulus)) * (1.0 / self.tau)
        self.v += torch.where(active, dv, 0.0)
        self.refractory.sub_(1).clamp_(min=0)
        self.spike = (self.v >= self.v_threshold) & active
        self.spike_count += self.spike
        self.v.masked_fill_(self.spike, self.v_reset)
        self.refractory.masked_fill_(self.spike, self.refractory_duration)

        # WhiteMatterEngine: 이전 스파이크 중 지연 시간이 지난 신호만 전달.
        self.tick += 1
        self.spike_history[self.tick % self.history_length] = self.spike
        slots = (self.tick - self.delay) % self.history_length
        arrived = self.spike_history[slots, :, self.source].T
        self.current.zero_()
        self.current.index_add_(1, self.target, arrived.to(torch.float32))

        # SpinalMotorInterface: 최근 20ms의 +그룹/-그룹 평균 차이.
        activity = self.spike[:, self.motor_ids].float().mean(dim=2)
        self.motor_history[self.tick % self.window] = activity
        self.history_count.add_(1).clamp_(max=self.window)
        rate = self.motor_history.sum(dim=0) / self.history_count
        return ((rate[:, ::2] - rate[:, 1::2]) * 3).clamp(-1, 1)

    @torch.no_grad()
    def process(self, actions, steps):
        stimulus = self.stimulus(actions)
        for _ in range(steps):
            command = self.step(stimulus)
        return command

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.v[ids] = self.v_rest
        self.refractory[ids] = 0
        self.current[ids] = 0
        self.spike[ids] = False
        self.spike_count[ids] = 0
        self.spike_history[:, ids] = False
        self.motor_history[:, ids] = 0
        self.history_count[ids] = 0


def make_cuda_spinal_action(cfg, env):
    # Isaac Sim 초기화 이후 Action 클래스를 import한다.
    from isaaclab.envs.mdp.actions.joint_actions import JointPositionAction

    class CudaSpinalAction(JointPositionAction):
        def __init__(self, cfg, env):
            super().__init__(cfg, env)
            self.snn = CudaSpinalSNN(self.num_envs, self.device)
            self.steps = round(env.cfg.sim.dt * env.cfg.decimation * 1000)
            print("CORE CUDA:", self.snn.total_neurons,
                  "atlas neurons,", len(self.snn.active_ids), "active neurons per environment")

        def process_actions(self, actions):
            commands = (self.snn.process(actions, self.steps) * 2.0).clamp(-1.0, 1.0)
            super().process_actions(commands)
            self._raw_actions[:] = actions

        def reset(self, env_ids=None):
            super().reset(env_ids)
            self.snn.reset(env_ids)

    return CudaSpinalAction(cfg, env)

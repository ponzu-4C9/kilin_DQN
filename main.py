import torch
import torch.nn as nn
import torch.optim as optim
import random
import numpy as np
from collections import deque
# 外部ファイルのクラス名を修正 (ユーザーコード内のインポートを基に、クラス名が 'KilnEnvPyTorch' から 'KilnEnv' に変更されていると仮定)
from kilinenv_PyTorch import KilnEnvPyTorch as KilnEnv 
import time
import math
from torch.utils.tensorboard import SummaryWriter

# デバイスの設定 (GPUが使えれば使う)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Qネットワークの定義
class QNetwork(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(QNetwork, self).__init__()
        self.fc1 = nn.Linear(input_dim, 512)
        self.fc2 = nn.Linear(512, 512)
        self.fc3 = nn.Linear(512, 256)
        self.fc4 = nn.Linear(256, output_dim)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = torch.relu(self.fc3(x))
        x = self.fc4(x)
        return x

# ハイパーパラメータ
GAMMA = 0.97
LEARNING_RATE = 3e-4 

MEMORY_SIZE = 1000000 
EPSILON_START = 1.0
EPSILON_END = 0.05 

TARGET_UPDATE_FREQ = 100 
TOTAL_TIMESTEPS = 3600 * 20 
BATCH_SIZE = 16384
NUM_ENVS = 16384
env = KilnEnv(num_envs=NUM_ENVS, device=str(device), max_steps=4000)
writer = SummaryWriter(log_dir="runs/dqn_kiln_experiment_1")

input_dim = env.observation_dim
output_dim = len(env.action_map)

# Qネットワークとターゲットネットワークの初期化
q_network = QNetwork(input_dim, output_dim).to(device)
target_network = QNetwork(input_dim, output_dim).to(device)
target_network.load_state_dict(q_network.state_dict())
target_network.eval()

# オプティマイザとリプレイバッファ
optimizer = optim.Adam(q_network.parameters(), lr=LEARNING_RATE)

# --- GPU リプレイバッファ（GPU が利用可能なときに有効） ---
class ReplayBufferGPU:
    def __init__(self, capacity, obs_shape, device):
        self.capacity = capacity
        self.device = device
        self.obs_buf = torch.empty((capacity, *obs_shape), dtype=torch.float32, device=device)
        self.next_obs_buf = torch.empty_like(self.obs_buf)
        self.act_buf = torch.empty((capacity,), dtype=torch.int64, device=device)
        self.rew_buf = torch.empty((capacity,), dtype=torch.float32, device=device)
        self.done_buf = torch.empty((capacity,), dtype=torch.float32, device=device)
        self.pos = 0
        self.size = 0

    def push(self, obs, act, rew, next_obs, done):
        # obs / next_obs can be numpy arrays or CPU tensors
        if not isinstance(obs, torch.Tensor):
            obs_t = torch.tensor(obs, dtype=torch.float32, device=self.device)
        else:
            obs_t = obs.to(self.device)
        if not isinstance(next_obs, torch.Tensor):
            next_obs_t = torch.tensor(next_obs, dtype=torch.float32, device=self.device)
        else:
            next_obs_t = next_obs.to(self.device)
        # Copy into preallocated buffers for efficiency
        self.obs_buf[self.pos].copy_(obs_t)
        self.next_obs_buf[self.pos].copy_(next_obs_t)
        self.act_buf[self.pos] = int(act)
        self.rew_buf[self.pos] = float(rew)
        self.done_buf[self.pos] = float(done)
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def __len__(self):
        return int(self.size)

    def push_batch(self, obs_batch, acts, rews, next_obs_batch, dones):
        """Push a batch of experiences at once.
        obs_batch, next_obs_batch: numpy array or torch tensor with shape (n, obs_dim)
        acts, rews, dones: array-like with length n
        """
        # Convert to CPU pinned tensors for non-blocking transfer
        if not isinstance(obs_batch, torch.Tensor):
            obs_cpu = torch.tensor(obs_batch, dtype=torch.float32, device='cpu').pin_memory()
        else:
            obs_cpu = obs_batch.to('cpu')
            if not obs_cpu.is_pinned():
                obs_cpu = obs_cpu.pin_memory()

        if not isinstance(next_obs_batch, torch.Tensor):
            next_obs_cpu = torch.tensor(next_obs_batch, dtype=torch.float32, device='cpu').pin_memory()
        else:
            next_obs_cpu = next_obs_batch.to('cpu')
            if not next_obs_cpu.is_pinned():
                next_obs_cpu = next_obs_cpu.pin_memory()

        acts_t = torch.tensor(acts, dtype=torch.int64, device=self.device)
        rews_t = torch.tensor(rews, dtype=torch.float32, device=self.device)
        dones_t = torch.tensor(dones, dtype=torch.float32, device=self.device)

        n = obs_cpu.shape[0]
        # Transfer to device once (non_blocking because data is pinned)
        obs_dev = obs_cpu.to(self.device, non_blocking=True)
        next_obs_dev = next_obs_cpu.to(self.device, non_blocking=True)

        # Write into circular buffer with possible wrap
        first = min(n, self.capacity - self.pos)
        self.obs_buf[self.pos:self.pos+first].copy_(obs_dev[:first])
        self.next_obs_buf[self.pos:self.pos+first].copy_(next_obs_dev[:first])
        self.act_buf[self.pos:self.pos+first].copy_(acts_t[:first])
        self.rew_buf[self.pos:self.pos+first].copy_(rews_t[:first])
        self.done_buf[self.pos:self.pos+first].copy_(dones_t[:first])

        if first < n:
            rem = n - first
            self.obs_buf[0:rem].copy_(obs_dev[first:])
            self.next_obs_buf[0:rem].copy_(next_obs_dev[first:])
            self.act_buf[0:rem].copy_(acts_t[first:])
            self.rew_buf[0:rem].copy_(rews_t[first:])
            self.done_buf[0:rem].copy_(dones_t[first:])

        self.pos = (self.pos + n) % self.capacity
        self.size = min(self.size + n, self.capacity)

    def sample(self, batch_size):
        idx = torch.randint(0, self.size, (batch_size,), device=self.device)
        return (self.obs_buf[idx], self.act_buf[idx], self.rew_buf[idx],
                self.next_obs_buf[idx], self.done_buf[idx])

# Initialize memory depending on device
if device.type == 'cuda':
    memory = ReplayBufferGPU(MEMORY_SIZE, (input_dim,), device=device)
else:
    memory = deque(maxlen=MEMORY_SIZE)

# ε-greedyポリシー
epsilon = EPSILON_START
# 正確な「環境ステップ数」に基づく減衰用設定
# EPSILON_DECAY_ENV_STEPS: ε を EPSILON_START -> EPSILON_END へ減衰させる総 env-step 数
EPSILON_DECAY_ENV_STEPS = max(1, TOTAL_TIMESTEPS * NUM_ENVS)
# 1 env-step あたりの対数減衰量
_log_decay_per_env_step = math.log(EPSILON_END / EPSILON_START) / EPSILON_DECAY_ENV_STEPS
# 累積の環境ステップ数（env-step = 1 env が 1 ステップ進むと +1）
env_steps = 0

# リプレイバッファからサンプリング（ピンメモリ + 非同期転送対応）
def sample_memory(memory, batch_size):
    # If using GPU replay buffer, sample returns tensors already on device
    if hasattr(memory, 'sample'):
        return memory.sample(batch_size)

    batch = random.sample(memory, batch_size)
    states, actions, rewards, next_states, dones = zip(*batch)

    # states / next_states は ndarray のリストになっている想定なので stack してから tensor に
    states_t = torch.tensor(np.stack(states), dtype=torch.float32).pin_memory()
    actions_t = torch.tensor(actions, dtype=torch.int64).pin_memory()
    rewards_t = torch.tensor(rewards, dtype=torch.float32).pin_memory()
    next_states_t = torch.tensor(np.stack(next_states), dtype=torch.float32).pin_memory()
    dones_t = torch.tensor(dones, dtype=torch.float32).pin_memory()

    # 非同期で GPU に転送（device が CPU の場合は同期になる）
    return (
        states_t.to(device, non_blocking=True),
        actions_t.to(device, non_blocking=True),
        rewards_t.to(device, non_blocking=True),
        next_states_t.to(device, non_blocking=True),
        dones_t.to(device, non_blocking=True),
    )

# ----------------------------------------------------------------------
# 累積報酬トラッカーを追加
# (NUM_ENVS,) のテンソルで、各環境の現在のエピソードの累積報酬を保持
episode_rewards = torch.zeros(NUM_ENVS, device=device)
total_episodes_completed = 0
# ----------------------------------------------------------------------


# 学習ループ（ベクトル化）
try:
    obs, _ = env.reset()  # obs: (NUM_ENVS, input_dim)
    episode_start_time = time.time()
    loss = torch.tensor(0.0).to(device)
    # timestep は環境ステップ数（加算は NUM_ENVS ごと）
    timestep = 0 
    iteration = 0

    while True:
        iteration += 1

        # ε-greedy（バッチ）
        with torch.no_grad():
            qvals = q_network(obs.to(device))  # (NUM_ENVS, output_dim)
            greedy_actions = torch.argmax(qvals, dim=1)
        rand = torch.rand(NUM_ENVS, device=device)
        random_actions = torch.randint(0, output_dim, (NUM_ENVS,), device=device)
        actions = torch.where(rand < epsilon, random_actions, greedy_actions)

        # 環境を一括でステップ
        next_obs, rewards, terminated, truncated, _ = env.step(actions)
        dones = terminated | truncated
        
        # ----------------------------------------------------------------------
        # 累積報酬の更新
        episode_rewards += rewards
        
        # 終了したエピソードの報酬を処理
        done_idx = torch.nonzero(dones, as_tuple=False).squeeze(1)
        if done_idx.numel() > 0:
            completed_rewards = episode_rewards[done_idx]
            total_episodes_completed += done_idx.numel()

            # 報酬のログ出力と TensorBoard への記録
            mean_completed_reward = completed_rewards.mean().item()
            
            # 各エピソードの累積報酬を TensorBoard に記録
            for rew in completed_rewards:
                 writer.add_scalar("Episode/CumulativeReward", rew.item(), total_episodes_completed)

            print(f"--- Episode(s) Completed: {done_idx.numel()} ---")
            print(f"Total Episodes Completed: {total_episodes_completed}")
            print(f"Mean Cumulative Reward (last batch): {mean_completed_reward:.2f}")

            # 累積報酬をリセット
            episode_rewards[done_idx] = 0.0
            
            # 環境のリセット
            env.reset_envs(done_idx)
            # 部分リセット後の正しい観測を取得
            obs = env._get_obs()
            
        # ----------------------------------------------------------------------

        # リプレイバッファへ各エピソード分をまとめて追加（バッチ）
        # dones_batch はリセット後の obs には適用しない
        obs_batch = obs.cpu().numpy()
        next_obs_batch = next_obs.cpu().numpy()
        acts_batch = actions.cpu().numpy()
        rews_batch = rewards.cpu().numpy()
        dones_batch = dones.cpu().numpy()

        if hasattr(memory, 'push_batch'):
            memory.push_batch(obs_batch, acts_batch, rews_batch, next_obs_batch, dones_batch)
        else:
            # フォールバックして個別に追加
            for i in range(NUM_ENVS):
                memory.append((obs_batch[i], int(acts_batch[i]), float(rews_batch[i]), next_obs_batch[i], bool(dones_batch[i])))

        obs = next_obs

        # 学習
        if len(memory) >= BATCH_SIZE:
            states, actions_b, rewards_b, next_states, dones_b = sample_memory(memory, BATCH_SIZE)

            # Q値の計算
            q_values = q_network(states).gather(1, actions_b.unsqueeze(1)).squeeze()
            with torch.no_grad():
                # DQN の Q(s', a') を計算
                next_q_values = target_network(next_states).max(1)[0]
            target_q_values = rewards_b + GAMMA * next_q_values * (1 - dones_b)

            # 損失の計算とバックプロパゲーション
            loss = nn.MSELoss()(q_values, target_q_values)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        timestep += NUM_ENVS

        # ターゲットネットワークの更新
        if iteration % TARGET_UPDATE_FREQ == 0:
            target_network.load_state_dict(q_network.state_dict())
        
        # εの減衰（環境ステップ数に基づく正確な指数減衰）
        env_steps += NUM_ENVS
        epsilon = max(EPSILON_END, EPSILON_START * math.exp(_log_decay_per_env_step * env_steps))

        # ログの出力 (10イテレーションごと)
        if iteration % 10 == 0:
            elapsed_time = time.time() - episode_start_time
            minutes, seconds = divmod(int(elapsed_time), 60)
            
            # TensorBoard Logging
            writer.add_scalar("Train/Loss", loss.item(), timestep)
            writer.add_scalar("Train/Epsilon", epsilon, timestep)
            
            # ログ出力 (平均瞬時報酬は、そのステップで得られた全環境の平均)
            print(f"Timestep: {timestep}, Iteration: {iteration}, Epsilon: {epsilon:.4f}, Loss: {loss.item():.4f}, Mean Instant Reward: {rewards.mean().item():.4f}, Time: {minutes}m {seconds}s")
            writer.add_scalar("Train/MeanInstantReward", rewards.mean().item(), timestep)

except KeyboardInterrupt:
    print("\nTraining interrupted. Saving model...")
    torch.save(q_network.state_dict(), "dqn_kiln_controlv2.0.pth")
    print("Model saved as 'dqn_kiln_controlv2.0.pth'.")
finally:
    writer.close()
    print("TensorBoard writer closed.")
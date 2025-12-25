import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np
from kilinenv_PyTorch import KilnEnvPyTorch

# --- 設定 ---
MODEL_PATH = "dqn_kiln_controlv2.0.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_ENVS = 1

# --- Qネットワーク定義 ---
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

def main():
    print(f"Loading model from {MODEL_PATH}...")

    # 1. 環境設定
    env = KilnEnvPyTorch(num_envs=NUM_ENVS, device=str(DEVICE), max_steps=4000)
    input_dim = env.observation_dim
    output_dim = len(env.action_map)
    
    # 2. モデルロード
    model = QNetwork(input_dim, output_dim).to(DEVICE)
    try:
        model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True))
        model.eval()
        print("Model loaded successfully.")
    except FileNotFoundError:
        print(f"Error: Model file '{MODEL_PATH}' not found.")
        return

    # 3. シミュレーション実行
    obs, _ = env.reset()

    # 明示的に env のデバイスと形状に合わせたテンソルとして設定
    env.tau = torch.full((env.num_envs,), 700.0, device=env.device)
    env.K = torch.full((env.num_envs,), 350.0, device=env.device)
    env.L = torch.full((env.num_envs,), 70, device=env.device, dtype=torch.long)
    
    # データ記録用
    history_target = []
    history_current = []
    history_duty = []
    history_error = [] # 誤差 (Loss)
    history_steps = []
    
    total_reward = 0.0

    print("Running simulation...")
    
    steps = 0
    max_steps = env.max_steps
    
    with torch.no_grad():
        while steps < max_steps:
            # 現在の状態を取得
            current_temp = env.T_current.item()
            target_temp = env.T_target.item()
            
            # 誤差 (L1 Loss: 絶対誤差) の計算
            abs_error = abs(target_temp - current_temp)
            
            # 記録
            history_target.append(target_temp)
            history_current.append(current_temp)
            history_error.append(abs_error)
            history_steps.append(steps)

            # 行動選択
            q_values = model(obs.to(DEVICE))
            action = torch.argmax(q_values, dim=1)
            
            duty = env.action_map[action].item()
            history_duty.append(duty)

            # Step
            obs, reward, terminated, truncated, _ = env.step(action)
            total_reward += reward.item()
            
            steps += 1
            if terminated.item() or truncated.item():
                break

    # 平均誤差の計算
    mae = np.mean(history_error)
    print(f"Simulation Finished.")
    print(f"Total Reward: {total_reward:.2f}")
    print(f"Mean Absolute Error (MAE): {mae:.2f} degrees")

    # 4. グラフ描画 (3段構成)
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 12), sharex=True)

    # 上段: 温度
    ax1.plot(history_steps, history_target, 'r--', label='Target', linewidth=2, alpha=0.7)
    ax1.plot(history_steps, history_current, 'b-', label='Actual', linewidth=1.5)
    ax1.set_ylabel('Temp (°C)', fontsize=12)
    ax1.set_title(f'Kiln Control Result (Total Reward: {total_reward:.1f})', fontsize=14)
    ax1.legend(loc='upper left')
    ax1.grid(True, linestyle='--', alpha=0.6)

    # 中段: 操作量
    ax2.plot(history_steps, history_duty, 'g-', label='Heater Output', linewidth=1)
    ax2.fill_between(history_steps, history_duty, color='green', alpha=0.2)
    ax2.set_ylabel('Duty (0-1)', fontsize=12)
    ax2.set_ylim(-0.1, 1.1)
    ax2.legend(loc='upper right')
    ax2.grid(True, linestyle='--', alpha=0.6)

    # 下段: 誤差 (Loss)
    ax3.plot(history_steps, history_error, color='purple', label='Absolute Error (|Target - Actual|)', linewidth=1)
    ax3.fill_between(history_steps, history_error, color='purple', alpha=0.2)
    ax3.axhline(y=mae, color='orange', linestyle='--', label=f'Mean Error: {mae:.2f}°C')
    ax3.set_ylabel('Error (°C)', fontsize=12)
    ax3.set_xlabel('Time Steps', fontsize=12)
    ax3.legend(loc='upper right')
    ax3.grid(True, linestyle='--', alpha=0.6)

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()
import torch
import numpy as np

# 元の環境に合わせた定数
L_MAX = 90
TARGET_TEMP_MAX = 130

class KilnEnvPyTorch:
    """
    PyTorchを使用したベクトル化された窯温度制御環境。
    CPUまたはGPU上で複数の環境を並列にシミュレートします。
    """

    def __init__(self, num_envs=64, device="cpu", max_steps=10800):
        self.num_envs = num_envs
        self.device = torch.device(device)
        self.max_steps = max_steps
        
        self.T_ambient = 20.0
        self.delta_t = 1.0
        
        # アクションのマッピング: [0.0, 0.25, 0.50, 0.75, 1.00]
        self.action_map = torch.tensor([0.0, 0.25, 0.50, 0.75, 1.00], device=self.device)
        
        # --- 観測次元の更新 ---
        # 観測次元: 過去の入力の履歴(L_MAX) + step(1) + 過去のセンサー温度(L_MAX) + 未来のターゲット温度(L_MAX)
        self.observation_dim = L_MAX + 1 + L_MAX + L_MAX
        # ------------------------

    def reset(self, seed=None):
        if seed is not None:
            torch.manual_seed(seed)
            np.random.seed(seed)

        # --- 物理パラメータのランダム化 (num_envs,) ---
        self.tau = torch.empty(self.num_envs, device=self.device).uniform_(400, 800)
        self.K = torch.empty(self.num_envs, device=self.device).uniform_(200, 400)
        self.L = torch.randint(40, 81, (self.num_envs,), device=self.device) # 無駄時間

        # --- 初期状態 ---
        # T_currentを全て周囲温度(20.0)で初期化
        self.T_current = torch.full(
            (self.num_envs,), 
            self.T_ambient, 
            device=self.device, 
            dtype=torch.float
        )
        self.current_step = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)

        # --- 履歴の初期化 ---
        # 0.0 (OFF) で初期化
        self.output_history = torch.zeros((self.num_envs, L_MAX), device=self.device)
        
        # センサー温度履歴を周囲温度 (20.0) で初期化
        self.sensor_temp_history = torch.full(
            (self.num_envs, L_MAX), 
            self.T_ambient, 
            device=self.device
        )
        
        # --- プロファイルポイントの初期化 ---
        self.profile_times = torch.tensor([0, 1400, 2300, 3100, self.max_steps])
        self.profile_temps = torch.tensor([20, 90, 90, 130, 130])


        # 初期ターゲット (T_targetはステップ内で計算されるため、ここでは省略可能だが、一貫性のために計算)
        self.T_target = self._compute_profile_target(self.current_step)

        return self._get_obs(), {}

    def _compute_profile_target(self, t_steps):
        """
        プロファイルのベクトル化された線形補間。
        t_steps: 現在のステップの (num_envs,) または (num_envs, N) テンソル
        """
        t = t_steps.float()
        
        # t_stepsが(N,)の場合に対応するため、num_envsを取得
        num_envs = t.size(0)
        is_batch_of_steps = t.dim() == 2 # (num_envs, N) の形か

        times = self.profile_times.to(self.device).float()
        temps = self.profile_temps.to(self.device).float()
        
        t_A = times[:-1] 
        t_B = times[1:]   
        T_A = temps[:-1] 
        T_B = temps[1:]   
        
        # t を (num_envs, 1) または (num_envs, N) に統一
        t_env = t if is_batch_of_steps else t.unsqueeze(1) 
        
        # t_B と t_A を t_env の形状にブロードキャスト
        
        # t_Bを(1, len(t_B))から(num_envs, len(t_B))へ拡張
        t_B_expanded = t_B.expand(num_envs, -1)
        
        # 1. 各時刻 t がどの区間 i に属するかを特定
        # float_tensor は (num_envs, 4) または (num_envs, N, 4) の形状になる。
        # ここでは、t_env (num_envs, N) と t_B (4,) の比較なので、結果は (num_envs, N, 4)
        bool_tensor = t_env.unsqueeze(-1) < t_B 
        float_tensor = bool_tensor.float() 

        # argmax は最後の次元 (4) で実行し、区間インデックスを得る
        segment_indices = torch.argmax(float_tensor, dim=-1, keepdim=True) # (num_envs, N, 1) または (num_envs, 1)
        
        # t_A, T_A, t_B, T_B をギャザー操作できるように、(num_envs, N, 4) になるように準備
        
        # t_A, t_B, T_A, T_B を (num_envs, 1, 4) に拡張
        t_A_expanded_gather = t_A.expand(num_envs, t_env.size(1) if is_batch_of_steps else 1, -1)
        t_B_expanded_gather = t_B.expand(num_envs, t_env.size(1) if is_batch_of_steps else 1, -1)
        T_A_expanded_gather = T_A.expand(num_envs, t_env.size(1) if is_batch_of_steps else 1, -1)
        T_B_expanded_gather = T_B.expand(num_envs, t_env.size(1) if is_batch_of_steps else 1, -1)
        
        # 2. ギャザー操作
        t_A_env = torch.gather(t_A_expanded_gather, -1, segment_indices).squeeze(-1) # (num_envs, N) または (num_envs, 1)
        t_B_env = torch.gather(t_B_expanded_gather, -1, segment_indices).squeeze(-1)
        T_A_env = torch.gather(T_A_expanded_gather, -1, segment_indices).squeeze(-1)
        T_B_env = torch.gather(T_B_expanded_gather, -1, segment_indices).squeeze(-1)
        
        # 3. 線形補間を適用
        delta_t = t_B_env - t_A_env
        delta_T = T_B_env - T_A_env
        
        # 傾き (勾配)
        slope = delta_T / delta_t
        
        # T_target = T_A + slope * (t - t_A)
        targets = T_A_env + slope * (t_env - t_A_env)
        
        return targets.squeeze(1) if not is_batch_of_steps else targets

    def _get_obs(self):
        
        # 1. 未来の L_MAX ステップのターゲット温度を計算
        
        # 現在のステップから L_MAX ステップ先までのインデックス
        # 例: current_step=10 の場合、[11, 12, ..., 10+L_MAX]
        # (num_envs, L_MAX) テンソルを作成
        
        # current_step は (num_envs,)、torch.arange は (L_MAX,)
        steps_offset = torch.arange(1, L_MAX + 1, device=self.device) # (L_MAX,)
        
        # (num_envs, 1) + (L_MAX,) -> (num_envs, L_MAX) にブロードキャスト
        future_steps = self.current_step.unsqueeze(1) + steps_offset
        
        # max_steps を超えないようにクリップ
        future_steps = torch.min(future_steps, torch.tensor(self.max_steps, device=self.device))

        # 未来のターゲット温度を計算 (結果は (num_envs, L_MAX))
        T_target_future = self._compute_profile_target(future_steps)

        # 2. 観測の結合
        
        # 正規化された現在のステップ
        normalized_step = self.current_step.unsqueeze(1).float() / self.max_steps
        
        # 正規化された過去のセンサー温度
        normalized_sensor_history = self.sensor_temp_history / TARGET_TEMP_MAX
        
        # 正規化された未来のターゲット温度
        normalized_target_future = T_target_future / TARGET_TEMP_MAX
        
        # 観測の結合: L_MAX + 1 + L_MAX + L_MAX
        obs = torch.cat([
            self.output_history,                           # 過去の入力 (L_MAX)
            normalized_step,                                # 現在のステップ (1)
            normalized_sensor_history,                      # 過去のセンサー温度 (L_MAX)
            normalized_target_future                        # 未来のターゲット温度 (L_MAX)
        ], dim=1)
        
        return obs

    # --- step, reset_envs メソッドは省略 ---
    def step(self, actions):
        """
        actions: 離散アクション (0-4) の (num_envs,) テンソル
        """
        self.current_step += 1
        
        # 1. アクションをデューティサイクルにマッピング
        duty_cycles = self.action_map[actions]
        
        # 2. 各環境の L に基づいて遅延入力 u を取得
        gather_idx = (L_MAX - self.L).unsqueeze(1)
        # 安全のためインデックスを範囲内にクランプ (0..L_MAX-1)
        gather_idx = gather_idx.clamp(0, L_MAX - 1)
        input_u = torch.gather(self.output_history, 1, gather_idx).squeeze(1)
        
        # 3. 物理更新 (FOPDT)
        dT_dt = (self.K * input_u - (self.T_current - self.T_ambient)) / self.tau
        self.T_current += dT_dt * self.delta_t
        
        # センサーノイズの追加 (正規分布)
        noise = torch.randn(self.num_envs, device=self.device) * 0.5
        T_observed = self.T_current + noise
        
        # 4. 履歴の更新
        self.output_history = torch.roll(self.output_history, shifts=-1, dims=1)
        self.output_history[:, -1] = duty_cycles
        
        self.sensor_temp_history = torch.roll(self.sensor_temp_history, shifts=-1, dims=1)
        self.sensor_temp_history[:, -1] = T_observed
        
        # 5. ターゲットの更新 (現在のターゲットは報酬計算に必要)
        self.T_target = self._compute_profile_target(self.current_step)
        
        # 6. 報酬の計算
        error = self.T_target - self.T_current
        error_norm = error / TARGET_TEMP_MAX
        reward = -5.0 * torch.square(error_norm)
        
        is_small_error = torch.abs(error) <= 2.0
        bonus = torch.where(
            is_small_error, 
            torch.tensor(1.0, device=self.device), 
            torch.tensor(0.0, device=self.device)
        )
        reward += bonus
        
        # オーバーシュート (T_current > T_target) = error < 0 の検出
        is_overshoot = error < 0.0
        overshoot_penalty = torch.where(
            is_overshoot,
            -10.0 * torch.square(error / TARGET_TEMP_MAX),
            torch.tensor(0.0, device=self.device)
        )
        reward += overshoot_penalty
        
        # 7. 終了判定
        terminated = self.current_step >= self.max_steps
        truncated = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        
        return self._get_obs(), reward, terminated, truncated, {}

    def reset_envs(self, indices, seed=None):
        if isinstance(indices, torch.Tensor):
            idx = indices.to(self.device).long()
        else:
            idx = torch.tensor(list(indices), device=self.device, dtype=torch.long)
            
        n = idx.numel()
        if n == 0:
            return
            
        self.tau[idx] = torch.empty(n, device=self.device).uniform_(400, 800) 
        self.K[idx] = torch.empty(n, device=self.device).uniform_(200, 400) 
        self.L[idx] = torch.randint(40, 81, (n,), device=self.device)
        
        self.T_current[idx] = self.T_ambient
        self.current_step[idx] = torch.zeros(n, device=self.device, dtype=torch.long)
        
        self.output_history[idx, :] = 0.0
        self.sensor_temp_history[idx, :] = self.T_ambient 
            
        self.T_target[idx] = self._compute_profile_target(self.current_step[idx])

if __name__ == "__main__":
    # クイックテスト
    device = "cuda" if torch.cuda.is_available() else "cpu"
    env = KilnEnvPyTorch(num_envs=4, device=device)
    obs, _ = env.reset()
    
    # 観測次元のチェック: L_MAX + 1 + L_MAX + L_MAX = 90 + 1 + 90 + 90 = 271
    expected_dim = 90 + 1 + 90 + 90
    print(f"L_MAX: {L_MAX}")
    print(f"Expected Obs Dimension: {expected_dim}")
    print(f"Actual Obs Dimension: {obs.shape[1]}")
    print(f"Initial Obs Shape: {obs.shape}")
    assert obs.shape[1] == expected_dim

    # ターゲット温度（未来の）部分のチェック
    # 未来のターゲット温度は観測テンソルの最後の L_MAX 要素
    T_future_norm = obs[:, -L_MAX:] 
    
    # 初期ステップ (t=0) なので、未来のターゲットは T_target(t=1) から T_target(t=L_MAX)
    # T_target(t=1) ~ T_target(t=90) の範囲は 20度 (t=0) から 90度 (t=1400) の間
    
    # t=1のターゲット（最初の区間の開始T_A=20, T_B=90, t_A=0, t_B=1400）
    t1_target = 20 + (90-20) * (1-0) / (1400-0)
    t1_target_norm = t1_target / TARGET_TEMP_MAX
    print(f"Target at t=1: {t1_target:.2f} ({t1_target_norm:.4f} normalized)")
    print(f"Observed T_target_future[0, 0]: {T_future_norm[0, 0].item():.4f}")
    assert torch.allclose(T_future_norm[:, 0], torch.tensor(t1_target_norm, device=device), atol=1e-4)

    actions = torch.randint(0, 5, (4,), device=device)
    next_obs, rewards, term, trunc, _ = env.step(actions)
    print(f"\nReward (t=1): {rewards}")
    print(f"Next Obs Shape: {next_obs.shape}")
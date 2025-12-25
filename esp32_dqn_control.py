import torch
import torch.nn as nn
import numpy as np
import serial
import time
import sys
import matplotlib.pyplot as plt
import csv

# --- 設定 ---
# ESP32が接続されているシリアルポートを指定してください (例: 'COM3', '/dev/ttyUSB0')
SERIAL_PORT = 'COM5' 
BAUD_RATE = 115200
MODEL_PATH = 'dqn_kiln_controlv1.2.pth'

# 定数 (学習時の環境設定と一致させる必要があります)
L_MAX = 90
TARGET_TEMP_MAX = 150
ACTION_MAP = [0.0, 0.25, 0.50, 0.75, 1.00]

# 目標温度の設定
TARGET_time = [0,1400,3200,4000,9400]
TARGET_TEMP = [20,90,90,130,130]

# --- QNetwork 定義 (学習時と同じ構造) ---
class QNetwork(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(QNetwork, self).__init__()
        self.fc1 = nn.Linear(input_dim, 128)
        self.fc2 = nn.Linear(128, 128)
        self.fc3 = nn.Linear(128, output_dim)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = self.fc3(x)
        return x

def main():
    # デバイスの設定
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # モデルのロード
    input_dim = 1 + 1 + L_MAX
    output_dim = len(ACTION_MAP)
    
    try:
        model = QNetwork(input_dim, output_dim).to(device)
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
        model.eval()
        print(f"Successfully loaded model: {MODEL_PATH}")
    except Exception as e:
        print(f"Error loading model: {e}")
        return

    # 過去の出力履歴 (L_MAX分) を初期化
    output_history = np.zeros(L_MAX)

    # シリアル通信の開始
    try:
        ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=1)
        print(f"Connected to ESP32 on {SERIAL_PORT}")
    except Exception as e:
        print(f"Could not open serial port {SERIAL_PORT}: {e}")
        print("Please check the SERIAL_PORT setting in the script.")
        return

    # ESP32の再起動待ち
    print("Waiting for ESP32 to initialize...")
    time.sleep(1)

    print(f"Control started. Target Temperature: {TARGET_TEMP} C")
    print("Press Ctrl+C to stop.")

    t0 = time.time()

    # --- グラフ用データ ---
    times, temps, targets, duties = [], [], [], []

    # --- リアルタイムグラフ初期化 ---
    plt.ion()
    fig, ax = plt.subplots()
    line1, = ax.plot([], [], label='Temp (C)')
    line2, = ax.plot([], [], label='Target (C)')
    line3, = ax.plot([], [], label='Duty')
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Value')
    ax.legend()

    try:
        while True:
            if ser.in_waiting > 0:
                line = ser.readline().decode('utf-8').strip()
                if not line:
                    continue
                try:
                    now = time.time() - t0
                    current_temp = float(line)
                    target = np.interp(now, TARGET_time, TARGET_TEMP, left=TARGET_TEMP[0], right=0)
                    if target == 0:
                        print("完了")
                        break
                    error_norm = (target - current_temp) / TARGET_TEMP_MAX
                    target_norm = target / TARGET_TEMP_MAX
                    obs = np.concatenate(([error_norm], [target_norm], output_history))
                    obs_t = torch.tensor(obs, dtype=torch.float32).unsqueeze(0).to(device)
                    with torch.no_grad():
                        q_values = model(obs_t)
                        action_idx = torch.argmax(q_values).item()
                    duty = ACTION_MAP[action_idx]
                    ser.write(f"{duty:.2f}\n".encode('utf-8'))
                    output_history = np.roll(output_history, -1)
                    output_history[-1] = duty
                    print(f"Temp: {current_temp:6.2f} C | Target: {target:6.2f} C | Action (Duty): {duty:.2f}")
                    # データ保存
                    times.append(now)
                    temps.append(current_temp)
                    targets.append(target)
                    duties.append(duty)
                    # グラフ更新
                    line1.set_data(times, temps)
                    line2.set_data(times, targets)
                    line3.set_data(times, duties)
                    ax.relim()
                    ax.autoscale_view()
                    plt.pause(0.01)
                except ValueError:
                    print(f"Received: {line}")
            time.sleep(0.01)
    except KeyboardInterrupt:
        print("\nStopping control...")
        try:
            ser.write("0.00\n".encode('utf-8'))
            print("Heater turned off.")
        except:
            pass
    finally:
        ser.close()
        print("Serial port closed.")
        # CSV保存
        with open('kiln_log.csv', 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['time', 'temp', 'target', 'duty'])
            for row in zip(times, temps, targets, duties):
                writer.writerow(row)
        print('Data saved to kiln_log.csv')
        plt.ioff()
        plt.show()

if __name__ == "__main__":
    main()

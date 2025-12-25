# kiln_log.csv を読み込み、時刻をインデックスにして指定間隔でリサンプリングし、
# 'temp' と 'target' を平均、'duty' を最後の値で集計して新しい CSV を出力するスクリプトです。
#
# - 入力: kiln_log.csv（'time' 列は秒単位または pandas.to_timedelta で扱える形式）
# - 設定: sampling_frequency（例: '10S' = 10秒、'1T' = 1分）
# - 出力: resampled_data_<sampling_frequency>.csv
#
# 使い方のポイント:
# - 元データの時間列が秒数ならこのまま動作します。
# - 'temp','target','duty' の集約方法は用途に応じて変更できます。

import pandas as pd
df = pd.read_csv('kiln_log.csv')


df['time'] = pd.to_timedelta(df['time'], unit='s')
df = df.set_index('time')
#データの間隔に応じて '100S' や '100T'（100分）などを検討
sampling_frequency = '100S' 
# -----------------------------------------------

# 3. リサンプリングの実行
#    'temp', 'target' は平均値 (mean) で集計
#    'duty' は最大値 (max) や最後の値 (last) など、目的に応じて選択
resampled_df = df.resample(sampling_frequency).agg({
    'temp': 'mean',
    'target': 'mean',
    'duty': 'last' # あるいは 'last' など、目的に合わせて変更
})

# 4. インデックス（Timedelta）を秒数の整数（小数点以下切り捨て）にして CSV 出力
resampled_df = resampled_df.reset_index()
# Timedelta を秒に変換して小数点以下を切り捨て（整数化）
if pd.api.types.is_timedelta64_dtype(resampled_df['time']):
    resampled_df['time'] = resampled_df['time'].dt.total_seconds().astype(int)
else:
    # すでに数値の場合は float→int に変換して小数点以下を切り捨て
    resampled_df['time'] = resampled_df['time'].astype(float).astype(int)

# カラム順を time, temp, target, duty の順にする（存在する場合）
cols = ['time'] + [c for c in ['temp', 'target', 'duty'] if c in resampled_df.columns]
resampled_df = resampled_df[cols]

output_filename = f'resampled_data_{sampling_frequency}.csv'
resampled_df.to_csv(output_filename, index=False)

print(f"✅ 処理が完了し、'{output_filename}' に出力されました。")
print("\n--- サンプル出力（最初の5行） ---")
print(resampled_df.head())
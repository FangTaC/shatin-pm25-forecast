# 如何准确预测沙田未来3小时的PM2.5浓度

用最近 24 小时的观测值，分别预测沙田未来第 1、2、3 小时的 PM2.5 浓度（µg/m³）。[下载模型与评估结果（v1.0.0）](https://github.com/FangTaC/shatin-pm25-forecast/releases/tag/v1.0.0)

## 观测数据

沙田和大埔的逐小时细悬浮粒子（FSP，即 PM2.5）浓度来自香港特别行政区政府环境保护署。原始记录日期为 2021-01-01 至 2025-12-31，共 43,824 个小时，两站同时有读数的小时数为 41,555。[下载 CSV](data/pm25_hourly.csv) · [环保署历史数据查询](https://cd.epic.epd.gov.hk/EPICDI/air/station/?lang=en)

| CSV 列名 | 含义 |
| --- | --- |
| `hour_end_hkt` | 香港时间（UTC+8）的小时结束时刻。原表的 01 记为当日 01:00，24 记为次日 00:00。 |
| `shatin_pm25` | 沙田 PM2.5 浓度，单位为 µg/m³。 |
| `tai_po_pm25` | 大埔 PM2.5 浓度，单位为 µg/m³。 |

原表中的 N.A. 在 CSV 中保留为空。训练和测试均选用两站连续 24 小时观测完整、且沙田随后 3 小时均有实测值的窗口。每个窗口完整落在同一数据分区内。

## 模型与使用

两个模型均为 32 维隐藏状态的单层 GRU，末端线性层一次输出三个小时的沙田浓度。输入是由早到晚排列的 float32 原始浓度。训练集的标准化参数已保存在模型内。文件使用 PyTorch 2.11.0 以 TorchScript 格式导出，可在 CPU 上加载。

| 文件 | 输入形状 | 每小时的特征顺序 |
| --- | --- | --- |
| `shatin_gru.pt` | [批大小, 24, 1] | 沙田 |
| `shatin_taipo_gru.pt` | [批大小, 24, 2] | 沙田、大埔 |

以下示例从项目根目录读取 CSV，并使用已下载到当前目录的双站模型。示例使用文件中首个完整窗口。

```python
import pandas as pd
import torch

data = pd.read_csv("data/pm25_hourly.csv", index_col="hour_end_hkt")
features = data[["shatin_pm25", "tai_po_pm25"]]
complete = features.notna().all(axis=1).rolling(24).sum().eq(24)
end = features.index.get_loc(complete[complete].index[0])
window = features.iloc[end - 23:end + 1]
x = torch.tensor(window.to_numpy(), dtype=torch.float32).unsqueeze(0)
model = torch.jit.load("shatin_taipo_gru.pt", map_location="cpu").eval()
with torch.inference_mode():
    print(window.index[-1], model(x)[0].tolist())
```

## 时间划分与误差

2021–2023 年用于训练（16,493 个窗口），2024 年用于验证和选取权重（6,083 个窗口），2025 年用于测试（7,152 个窗口）。三种方法在完全相同的测试时点比较。表中为平均绝对误差（MAE，µg/m³），数值越低越好。

| 方法 | 第 1 小时 | 第 2 小时 | 第 3 小时 |
| --- | ---: | ---: | ---: |
| 沿用沙田当前浓度 | 1.658 | 2.399 | 2.882 |
| 沙田单站 GRU | 1.670 | 2.352 | 2.802 |
| 沙田＋大埔双站 GRU | 1.611 | 2.271 | 2.716 |

# 基于 CAN 信号的车道保持辅助系统异常检测

本项目使用车辆 CAN 窗口判断车道保持辅助系统（LKA）是否出现异常。每个窗口对应一帧道路图像。有符号 `LKA_error` 的窗口均值达到 0.25 时标为异常（类 2），否则为正常（类 1）。模型不使用标签、车道线位置、记录编号或绝对时间作为输入。

[模型总结](reports/model_summary.md) 汇总传统模型与深度学习实验。[早期实验日志](log.md) 保留分组验证和参数搜索记录。

## 可复现的基线

| 模型 | 输入列数 | Test AP | 精确率 | 召回率 | F1 | 误报 | 漏报 |
|---|---:|---:|---:|---:|---:|---:|---:|
| RBF-SVM | 23 | 0.5038 | 42.62% | 79.59% | 0.5552 | 105 | 20 |
| 随机森林 | 57 | 0.3605 | 38.14% | 83.67% | 0.5240 | 133 | 16 |

历史 Test 含 473 帧，其中 98 帧异常。随机森林多检出 4 帧，增加 28 次误报。该测试集多次用于课程实验，结果仅供比较。八轮优化的结果与设置保留在总结中，仓库不含这些实验的逐轮训练程序或权重。

## 本地运行

使用 Python 3.14，以下命令从仓库根目录执行。请自行取得有权使用的课程数据，解压到以下位置。保留原始记录目录及帧编号，预处理依靠对应图像确认配对。

```text
data/TESLA_AP3_MODEL3_v1/
├── Train/record…/can_0000.csv
│                frame_0000.jpg
└── Test/record…/can_0000.csv
                 frame_0000.jpg
```

```powershell
python -m pip install -r requirements.txt
python src/preprocess.py
python src/baselines.py train
python src/baselines.py evaluate
```

1. 预处理检查时间重叠与重复 CAN 文件，排除与测试集重叠的训练片段。原课程数据清理后有 2,409 个训练窗口。
2. 训练使用分组五折的折外分数选择 F1 最大的报警阈值，再用全训练集拟合。默认输出到 `models/`，包含 `svm_original.joblib`、`random_forest.joblib` 和 `lock.json`。
3. 评估在终端输出两个模型的 AP、AUC、精确率、召回率、F1 和混淆矩阵计数。请仅加载自己训练或来源可信的权重。

如果目标模型已存在，训练命令会停止以防覆盖。可在训练和评估命令后都加上 `--output models/new_run`。更换数据集后请重新预处理。

## 仓库结构

| 路径 | 内容 |
|---|---|
| [src/preprocess.py](src/preprocess.py) | 数据配对、标签生成、重叠检查 |
| [src/baselines.py](src/baselines.py) | 两份基线的训练和评估入口 |
| [src/](src/) | 特征工程、分组验证、历史搜索与诊断脚本 |
| [reports/model_summary.md](reports/model_summary.md) | 关键结果、模型选择与局限 |
| [reports/model_roadmap.md](reports/model_roadmap.md) | 后续验证计划 |

数据、生成的结果、二进制权重、课程文档和压缩包只保存在本地。历史搜索脚本依赖前序实验的中间表，通常无需运行。基线入口不使用历史特征缓存。

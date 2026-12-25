# 车道保持辅助系统异常检测

用车辆 CAN 信号和同步道路图像识别车道保持辅助系统（LKA）的异常窗口。每个窗口对应一帧图像。有符号 `LKA_error` 的窗口均值达到 0.25 时标为异常（类 2），其余为正常（类 1）。模型输入排除标签、记录编号和绝对时间。

[四个最佳模型](reports/model_summary.md) · [完整实验日志](log.md) · [训练与验证规则](TRAINING_RULES.md)

课程测试集共 473 帧，其中 98 帧异常。融合道路亮纹后，最佳 F1 达到 **0.7614**。与最高分的纯 CAN 方案相比，检出的异常数相同，误报少 1 帧。测试集已多次用于比较，仍需在新行程上验证。

## 本地准备

原始数据、模型权重、逐帧预测和中间表均未上传。实验环境为 Python 3.14.3。将有权使用的数据按以下结构放置，保留配对文件的相同编号。

```text
data/TESLA_AP3_MODEL3_v1/
├── Train/<record>/can_0000.csv
│                  frame_0000.jpg
└── Test/<record>/can_0000.csv
                   frame_0000.jpg
```

```bash
python -m pip install -r requirements.txt
python src/preprocess.py
python src/vision_audit.py
```

[预处理](src/preprocess.py)生成窗口特征并检查训练集与测试集的时间重叠。[图像审计](src/vision_audit.py)建立训练图像清单，输出目录 `results/vision/v25` 需为新路径。

## 复核已冻结的结果

以下命令适用于已有本地实验文件的环境。仅克隆仓库无法直接复现分数。训练脚本依赖前序实验的折外预测、划分清单和文件哈希，各轮配置见日志。

- [重新评估](src/evaluate_frozen.py)需要上述数据、特征和清单，以及 `models/candidates/` 下四个入选模型和共享组件 `ridge_mix` 的可信 joblib 权重。输出目录须为新路径。
- [生成清单](src/select_models.py)默认读取本地完整冻结评估 `results/test_texture61/` 中的指标、预测和哈希。首次生成时省略 `--refresh`。更新已有清单时会备份原文件。
- [核验清单](src/verify_selection.py)检查排名、权重哈希、阈值、报告和逐帧判定。

```bash
python src/evaluate_frozen.py --out results/new_check
python src/select_models.py --source results/test_texture61 --refresh
python src/verify_selection.py
```

第一条命令仅复核入选模型。后两条使用完整评估记录，分别更新并检查 `models/selected.json`、`results/selected/` 和模型总结。

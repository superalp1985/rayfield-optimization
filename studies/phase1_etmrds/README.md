# ET-MRDS Experimental Code

本目录是“事件触发的多分辨率方向搜索”Phase I 的可复现参考实现。

## 当前状态

- 已实现并运行 Phase I：估值型黑箱优化中的残差刷新、周期刷新、永不刷新、同候选局部搜索，以及 COBYQA、CMA-ES 强基线。
- 已按计划完成训练集调参、独立验证、冻结配置和封存测试。
- 封存测试未通过通用刷新优势 Gate I-B，因此按照预注册计划没有启动 Phase II 确认性实验。
- 原始封存结果、聚类 bootstrap、机制统计和图表均保存在 `results/` 与 `analysis/phase1_test/`。

正式报告见 [Phase I 封存实验报告](REPORT.md)。

## 环境

```powershell
python -m pip install -r outputs/etmrds/requirements.txt
$env:PYTHONPATH = (Resolve-Path "outputs/etmrds/src").Path
```

当前实验环境为 Windows、Python 3.14.3、24 个逻辑 CPU。封存测试使用 16 个进程。

## 测试

```powershell
python -m unittest discover -s outputs/etmrds/tests -v
```

测试覆盖：

- 四类函数的初值非最优与归一化 gap；
- oracle 对重复查询和超额请求的计数；
- 六种算法均不超过函数查询预算。

## 复现

### 1. 训练集调参

```powershell
python outputs/etmrds/scripts/tune_phase1.py `
  --output-dir work/etmrds/tuning_phase1 `
  --n-jobs 16 --instances 3 --instance-start 0 --reps 3 --budget 500
```

该脚本扫描 15 个候选配置，每个配置运行 432 个训练任务。训练实例索引为 0–2。

### 2. 验证

```powershell
python -m etmrds.runner `
  --phase phase1_validation `
  --config outputs/etmrds/configs/phase1_frozen.json `
  --output outputs/etmrds/results/phase1_validation.csv `
  --n-jobs 16
```

验证实例索引为 100–104，共 1,800 次运行。

### 3. 封存测试

```powershell
python -m etmrds.runner `
  --phase phase1_sealed_test `
  --config outputs/etmrds/configs/phase1_test.json `
  --output outputs/etmrds/results/phase1_sealed_test.csv `
  --n-jobs 16
```

测试实例索引为 200–209。四类函数 × 三维 × 十实例 × 20 个配对种子 × 六种算法，共 14,400 次运行。所有运行都使用 500 次函数查询预算。

### 4. 统计分析

```powershell
python -m etmrds.analysis `
  --input outputs/etmrds/results/phase1_sealed_test.csv `
  --output-dir outputs/etmrds/analysis/phase1_test `
  --bootstrap 10000
```

分析以“函数实例”为重采样簇，种子作为簇内重复测量，输出配对差值、95% 置信区间、Gate 判定和图表。

## 实现说明

### 目标函数

- `quadratic`：随机旋转、平移、条件数最高约 \(10^{3.5}\) 的病态二次函数。
- `narrow_valley`：随机旋转和平移的 Rosenbrock 型窄谷。
- `ackley`：带随机坐标权重、旋转、平移和尺度变化的 Ackley 型多峰函数。
- `rastrigin`：带随机坐标频率、旋转和平移的 Rastrigin 型多峰函数。

每个实例具有独立实例种子。实例种子与算法随机种子分离。

### ET-MRDS Phase I

- 方向：二维等角方向；其他维度为随机正交方向及反方向，共 \(2d\) 个方向。
- 近场：每条方向两个半径；远场刷新：每条方向三个半径并更新方向架。
- 缓存：保留绝对坐标的已查询点，不因移动覆盖。
- 预测器：局部高斯 RBF 加岭项，中心均值来自最近缓存点。
- 触发：近场批次预测 RMSE 相对历史误差指数平滑值超阈即触发。方向反转、曲率异常只预留，不进入首版主触发。
- 候选：新批次点与当前位置最大刷新半径内的缓存点；采用真实已观测最优，移动后滚动。
- 查询：所有重复查询、刷新、失败尝试均计入 500 次预算。

该实现刻意固定候选器，使残差刷新与周期刷新的差异主要来自方向架/远场刷新时机。

### 基线

- `cobyqa`：SciPy 1.17.1 的 COBYQA，初始信赖半径为 1.2。
- `cmaes`：`cma` 4.6.0，初始步长 0.6，固定最小种群 8，关闭镜像采样。

## 目录

```text
etmrds/
  configs/                   冻结配置与开发配置
  scripts/tune_phase1.py     训练集调参入口
  src/etmrds/
    functions.py             实例生成与已知最优
    oracle.py                统一查询计费
    algorithms.py            ET-MRDS 与外部基线
    runner.py                并行运行与结果落盘
    analysis.py              聚类 bootstrap、Gate 与图表
  tests/test_smoke.py
  results/                   封存测试、验证与开发运行结果
  analysis/phase1_test/      最终统计、图、机制诊断
```

## 解释边界

本次只检验 Phase I 的静态、确定性、仅函数值设定。没有运行噪声、动态突变、高维压力测试、连续路线、冒险值、时间余量或机会探索确认实验。未通过这些实验不能直接推出原设想的全部版本无效；它只否定了当前 Phase I 实现的“通用刷新优势”主张。

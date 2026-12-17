# MRDS-R Pilot Code

MRDS-R 是在 Phase I 负结果后提出的窄假设：在黑箱地形中，旋转方向架是否能在低命中率下发现固定局部跟踪看不到的宏观路线，并在扣除探测、试走和回退成本后产生正期望收益。

## 当前状态

- 已实现二维、分层、仅查询函数值的地形导航机制基准。
- 已实现全知动态规划 oracle、统一查询/时间/风险账本、局部跟踪和七种探索对照。
- 已完成小规模多地形 pilot、100 张新生成隐藏分叉地图的独立复核，以及固定状态探索实验。
- 结果不支持“结构化旋转方向架提高有效覆盖并产生净收益”：H1 与 H2 未通过，未进入事件调度和更大确认性实验。

正式报告：[MRDS-R 探索方向 Pilot 报告](REPORT.md)

## 环境与复现

使用与 Phase I 相同的 Python 环境：

```powershell
$env:PYTHONPATH = (Resolve-Path "outputs/mrds_r/src").Path
```

### 小规模多地形 pilot

```powershell
python -m mrds_r.runner `
  --phase pilot_v0 `
  --config outputs/mrds_r/configs/pilot_v0.json `
  --output outputs/mrds_r/results/pilot_v0.csv `
  --families S_single,Y_hidden_fork,D_deceptive,R_random `
  --maps 12 --map-start 0 --seeds 5 --n-jobs 16
```

### 独立隐藏分叉复核

```powershell
python -m mrds_r.runner `
  --phase y100_validation `
  --config outputs/mrds_r/configs/pilot_v0.json `
  --output outputs/mrds_r/results/y100_validation.csv `
  --families Y_hidden_fork `
  --maps 100 --map-start 100 --seeds 10 --n-jobs 16
```

### 固定状态机制实验

```powershell
python -m mrds_r.snapshot `
  --config outputs/mrds_r/configs/pilot_v0.json `
  --output outputs/mrds_r/results/snapshot_y100_validation.csv `
  --families Y_hidden_fork `
  --maps 100 --map-start 100 --seeds 10 --n-jobs 16
```

## 结构

```text
mrds_r/
  configs/pilot_v0.json
  src/mrds_r/
    maps.py          地形生成与全知 DP
    environment.py   导航、观测缓存、时间/查询/回退账本
    policies.py      局部跟踪与七种探索对照
    runner.py        闭环并行运行
    snapshot.py      固定状态探索实验
  results/           pilot、独立复核和固定状态原始结果
  analysis/          图表与机器可读摘要
```

## 口径

- 地图为 \(65\times129\) 分层栅格，起点 `(0,64)`，终点为任意 `x=64`。
- 前进行动为 `(1,-1)`、`(1,0)`、`(1,1)`；每次前进或回退消耗 1 时间单位。
- 查询预算 232，行动期限 74，初始风险额度为 1 次失败试走。
- 初始扫描与四次周期刷新各请求 8 个远场点，扫描占 1 时间单位。
- 目标值：`实际路径代价 + 0.01*唯一查询数 + 0.10*扫描请求数 + 256*超时`。
- 全知 oracle 使用同一地图、同一前进行动和相同行动期限约束，不含感知价格。

## 解释边界

这是二维、静态、确定性、离散行动的机制 pilot，不等同于连续规划或真实机器人。负结果否定的是当前“随机旋转刚性方向架”的实现，不是所有可能的主动感知策略。

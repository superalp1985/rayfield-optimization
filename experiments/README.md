# Experiments

## Directional frame geometry

```powershell
python experiments/run_direction_geometry.py --reps 30 --probes 3000
```

## Tail option and reuse

```powershell
python experiments/run_tail_option.py --campaigns 50000
```

## Tiny causal Transformer route consolidation

```powershell
python experiments/run_transformer_tail.py --seeds 3 --epochs 9
```

Both scripts write their outputs under `results/`.

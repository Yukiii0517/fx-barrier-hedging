# Hedging an FX option near its knockout barrier

For a daily monitored up-and-out call, should the hedge move all the way back to delta after each observation? A learned no-trade band trades only when the existing position falls outside an interval. A fixed band uses a constant width around the same delta.

![Learned minus fixed band scores at four simulated market conditions, with negative values favouring the learned band](comparison.png)

In the reference run at the training volatility of 10%, the learned band saved a small amount in expected cost. Its extra tracking error was small enough to leave a net improvement of 0.010 basis points. At 15%, the tracking penalty grew and the fixed band won.

| Simulation | Learned minus fixed, bp | Adjusted interval, bp |
|---|---:|---:|
| 7% volatility | −0.1601 | −0.1612 to −0.1589 |
| 10% volatility | −0.0100 | −0.0115 to −0.0086 |
| 15% volatility | +0.1249 | +0.1214 to +0.1285 |
| 10% with jumps | −0.0022 | −0.0042 to −0.0003 |

[Stress results](simultaneous.csv) use 2,097,152 fresh paths per scenario and a one-way fee of one basis point. Each policy sees the same paths. The intervals use batch resampling with a Bonferroni adjustment across eight contrasts. They condition on the fitted policies. The [initial evaluation](summary.csv) uses a separate sample of 262,144 paths per scenario.

## Does the ranking survive a refit?

A [full CPU refit](cpu_simultaneous.csv) and a [replay of the CUDA-trained policy](paired_replay_simultaneous.csv) both favoured the learned band at 10%. At 15%, the CPU refit scored 0.142 bp worse than the fixed rule, while the CUDA-trained policy scored 0.223 bp better. The intervals above measure path uncertainty for a given fit. They omit variation across fits. Different random draws and fitted weights prevent a hardware-only interpretation.

## Contract and policy

- The simulated spot and strike start at one. The barrier is 1.04, maturity is 21 trading days and both interest rates are zero. A touch permanently cancels the option.
- [grid.py](grid.py) uses Gaussian convolution on log spot to compute the price and hedge. [control.cpp](control.cpp) gives an independent [Monte Carlo check](mc.csv).
- [hedge.py](hedge.py) learns two band widths with PyTorch and averages widths across three starts. The score adds mean transaction cost to mean squared replication error divided by 120, in basis-point units. Lower is better.
- [stress.py](stress.py) checks turnover and drawdown. [verify.py](verify.py) reconciles the cash flows, trades and knockout logic. Inspect [the example path](path.csv), [actions](actions.csv) and [fee sweep](frontier.csv).

Download [dashboard.html](dashboard.html) and open it locally to inspect a saved hedge action. The [CUDA evaluation](cuda_summary.csv) and [separate replay](paired_replay_simultaneous.csv) provide checks on a second set of fits. All prices and paths here are simulated.

The additional CPU run used Python 3.12, PyTorch 2.16.0, NumPy 2.2.6 and SciPy 1.15.3 with the full settings.

## Run

From the repository root, use Python 3.12 and a Bash shell. Install the dependencies in a fresh environment.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
bash run.sh cpu trial quick
```

The quick run checks the pipeline on a reduced sample. Use `bash run.sh cpu full` for the full configuration or replace `cpu` with `cuda` on a compatible GPU. Choose a fresh output folder each time. The script trains new models and saves their weights, tables and an offline dashboard there. Random draws and fitted results can vary across devices.
 
The quick run uses one fit and 8,192 initial evaluation paths per scenario. For an optional independent check, compile `control.cpp` with a C++17 compiler and compare its output to `mc.csv`.

# Three research directions for CoreWeir

CoreWeir can observe GPU processes through NVML and control work submitted by participating workloads. Start with the PyTorch demo, where CoreWeir owns the submission path and can count completed decode and training steps. Use the dashboard to report device and process activity.

The current scheduler defers training when its queue is full. On the RTX 5080 Laptop GPU, the scheduler reduced request p99 from 76–80 ms to 13–16 ms with SM slicing enabled in two short comparisons. Each mode finished 96 decode and 99 training steps. The adaptive mode moved about 85 training steps past the last decode. The NVML energy counter and integrated power samples disagreed, so these runs support a latency result. The next experiments should measure background progress during the request stream as well as total work.

| Direction | Control action | Main test |
|---|---|---|
| Predict usable GPU gaps | Admit a small unit of background work when it fits | Does training progress during foreground service without a p99 increase beyond the agreed limit? |
| Learn when to race to idle | Select a bounded power setting and release time for eligible work | Does device energy fall for matched work and the same observation horizon? |
| Predict GPU starvation upstream | Adjust how early the next batch is prepared and copied | Does time lost while waiting for inputs fall at the same memory budget? |

## 1. Predict usable GPU gaps

**Status:** Implemented in `python/dual_workload_demo.py` (`GapPredictor`, `--scheduler gap-predict`, `--arrival-trace {closed-loop,periodic,bursty}`, `--arrival-period-ms`, with separate host arrival and CUDA-event background duration clocks, adaptive miss backoff, and in-window vs. tail training reporting). Directions #2 and #3 remain open research.

**Hypothesis.** When foreground arrivals have predictable gaps, CoreWeir can complete more training during service than the current queue policy while meeting the foreground latency limit.

The existing scheduler responds when a queue slot is full. A gap predictor makes the decision earlier. It estimates when the foreground next needs the GPU and how long a candidate background unit could occupy resources. Use application timestamps for arrivals and CUDA events for GPU completion. Keep the two clocks separate when computing elapsed times.

1. Replay a fixed arrival trace with periodic, bursty, and irregular segments. Record actual arrival, submission and completion for each request.
2. Measure background durations at the current partition size and under foreground overlap. Start with two sizes of background work.
3. Use a rolling lower quantile of time until the next arrival and an upper quantile of background duration. Include outstanding work and a margin for launch overhead and contention.
4. Admit work only when its estimated finish fits inside the predicted gap. Revert to the current queue policy when the history is short or recent predictions miss too often.

For example, a conservative gap estimate of 5 ms can fit a 2 ms unit with a 1 ms margin when the background stream has no queue. This is an admission rule. A foreground arrival can still come early, and an admitted kernel may still be running.

If training uses microbatches, preserve the effective batch size and optimizer step count. Verify loss scaling and gradient accumulation on a fixed input before comparing throughput. Count both examples and full optimizer steps. Report the time from the final request to the last training completion.

**First experiment.** Compare the existing policy, a fixed small background queue, and predictive admission on the same arrival traces. Use an offline policy with known future arrivals to estimate how much improvement the trace permits. Keep that policy out of live decisions. Advance only if the predictor improves in-window training progress at the agreed p99 limit on held-out traces. Compare results with SM slicing on and off.

BubbleTea predicts slack from expert routing and fills it with short fine-tuning work. CoreWeir would test slack from request timing on one shared GPU. [Harvesting Expert-Parallel Bubbles for Fine-Tuning](https://arxiv.org/abs/2611.24496)

## 2. Learn when to race to idle

**Hypothesis.** The energy-minimizing policy changes with backlog, upcoming deadlines, and how long the device can stay idle after work completes.

A lower power setting may extend the time the GPU stays active. Finishing a burst earlier may leave a longer idle interval. Measure both strategies over identical request traces and a common end time that includes the idle tail. Predefine the completed work requirement and treat any unfinished work at the end as a constraint violation.

1. Start with the default policy, a bounded lower power setting where the driver permits it, and immediate versus delayed release of eligible background work.
2. Profile each option in randomized blocks. Record queue depth, recent request rate, temperature, clock behavior, and AC or battery state before each block.
3. Keep a small table of measured energy, foreground p99, and completed work for each condition. Use an agreed latency limit and a minimum background throughput to rule out poor choices.
4. Test a constrained contextual bandit only if a fixed policy or a small lookup table leaves a repeatable gain. Restrict its trials to settings that passed the earlier checks and return to the default on telemetry loss or repeated latency violations.

Power caps affect the whole device. Start with an isolated, opt-in workload and verify that the application can restore the original cap. If this laptop rejects writes, compare work release policies with its stock power management. Keep cap support separate from the energy result.

**First experiment.** Compare NVML counter deltas with the integral of timestamped power samples over the same windows. Record sampling gaps and idle duration. If a wall meter is available, use it to answer the separate question of whole-system energy. Fix the meter and its comparison rule before collecting scored results. Advance when conservative paired intervals support an energy reduction at matched work and the latency limit. Report absolute joules and joules per decode at the fixed training count.

Zeus studies how to choose energy-efficient training settings. CoreWeir would add short mixed workloads, an explicit idle tail, and a foreground deadline. [Zeus](https://www.usenix.org/conference/nsdi23/presentation/you)

## 3. Predict GPU starvation upstream

**Hypothesis.** Input readiness can predict avoidable GPU idle time early enough to adjust prefetch and reduce stalls without exceeding a memory budget.

Define an input stall as time when the managed GPU queue empties, work is due, and the next required input is unavailable. Timestamp CPU preparation, transfer submission and completion, and GPU submission and completion. Track ordinary idle time separately. Time spent in already-enqueued kernels or waiting for their execution belongs to a different cause.

1. Add a controlled input source to the demo or use a participating PyTorch workload with real decode and preprocessing. The demo currently reuses device tensors and cannot reproduce an input stall by itself.
2. Compare the estimated time until the ready queue empties with a moving estimate of time until the next batch is transferable. An empty queue estimate alone cannot identify the cause.
3. Raise prefetch depth by one within a fixed host and device memory budget when a stall is likely. Lower the depth after a sustained surplus. Preserve sample order and optimizer semantics.
4. Test CPU preparation delays and transfer delays separately. If a transfer competes with foreground work, measure its effect on request p99 before allowing it to start earlier.

**First experiment.** Replay the same input IDs. Use real operations with controlled CPU delays to test whether the predictor distinguishes input stalls from idle time with no demand. Compare fixed prefetch depths, a low-watermark rule, and prediction. Then repeat with a variable-cost input workload. Advance if prediction reduces input-starved time or improves throughput while holding the memory and latency limits.

DataHelix studies coordination between input preparation and GPU progress in distributed multimodal training. CoreWeir would test a smaller control loop for a participating workload on one machine. [DataHelix](https://arxiv.org/abs/2611.09411)

## Experiment order

1. Record a common trace with request arrivals, CUDA events, foreground and background counts, partition settings, and both NVML energy readings.
2. Test gap prediction first on the existing demo. Measure how much training currently moves to the tail.
3. Check energy measurement before selecting a power policy. Keep power and scheduling changes separate in the first comparisons.
4. Add input timing to a workload with a real producer and test starvation prediction.

Use the same traces and input order within each pair. Interleave policy order and record driver version, clocks, temperature, and power source. Use independent paired runs as the unit of analysis. Choose run length, latency limit, memory budget, and minimum worthwhile effect before scoring held-out traces. Report misses, fallback events, and missing measurements with the main results.

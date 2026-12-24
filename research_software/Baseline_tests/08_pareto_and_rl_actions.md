# Pareto analysis and future DRL action space

The baseline matrix is deliberately broader than the action space that should be
given to recurrent PPO. Its purpose is to discover which configurations are useful.

The 2026-10-22 decision is to start with SB3-Contrib PPO/LSTM, leaving GRU as an
optional extension. Remote inference will not be rejected solely for missing the
local latency targets. See [quality sequences and current RL scope](10_rl_quality_sequences.md)
for the accepted decisions, required paired quality evidence and open reward choices.

## Candidate objectives

- model quality on frozen v2;
- field detection stability;
- end-to-end latency and 200 ms deadline rate;
- energy and thermal cost;
- uplink/downlink traffic;
- server queue and resource cost;
- failure probability.

## Dominance filtering

A configuration is dominated when another configuration is at least as good on
all relevant objectives and materially better on one, within uncertainty. Remove
dominated actions before reinforcement learning to reduce exploration cost and
avoid teaching the agent obviously poor choices.

Possible surviving actions might include a fast local NPU model, a
high-resolution local option and one or more remote capacity levels. This is only
an example; the baseline evidence must determine the final set.

## State candidates to freeze during October

- recent latency and deadline rate;
- device temperature, battery/power and CPU/RAM state;
- network RTT, throughput and payload size;
- server queue, GPU load and VRAM;
- model/accelerator currently active;
- confidences, missing detections and PPE/person pixel scale;
- frame entropy or blur indicator;
- filtered trends or predictions, if a temporal estimator is enabled.

## Trace collection

Static baseline runs are necessary but insufficient for training an adaptive
agent. Later traces should contain controlled transitions in network quality,
server load, temperature, scene difficulty and operator distance.

Split training, validation and test traces by complete sessions or days, not by
random frames, to avoid temporal leakage. Preserve raw traces so reward functions
can be redesigned without recollecting every experiment.


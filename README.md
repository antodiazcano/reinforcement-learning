# Policy Gradient Pong

A compact PyTorch implementation of a policy-gradient agent learning to catch
a bouncing ball in Pong.

<p align="center">
  <img src="images/pgm.png" alt="REINFORCE algorithm" width="831">
</p>

## Demo

### With intermediate rewards

<p align="center">
  <img src="images/pong_agent.gif" alt="Agent trained with intermediate rewards playing Pong" width="385">
</p>

<p align="center"><sub>Ten seconds of gameplay.</sub></p>

### Without intermediate rewards

<p align="center">
  <img src="images/pong-agent_no_intermediate_rewards.gif" alt="Agent trained with only win and loss rewards playing Pong" width="385">
</p>

<p align="center"><sub>Ten seconds of gameplay. With only win and loss rewards, the agent tends to move right until the ball is about to fall, reacting much later than the shaped-reward agent.</sub></p>

## How it works

The agent observes the paddle position, ball position, and ball velocity. A
small MLP turns that five-value state into probabilities for three actions:
move left, stay still, or move right. After each episode, discounted rewards
update the policy with REINFORCE.

```mermaid
flowchart LR
    S[Game state] --> P[MLP policy]
    P --> A[Left · Stay · Right]
    A --> G[Pong]
    G --> R[Reward]
    R --> P
```

Rewards provide both immediate guidance and a clear objective:

- `+10` for catching the ball and `-10` for missing it.
- `+0.05` when the paddle moves closer to the ball and `-0.05` otherwise.

The smaller pair are shaping rewards: they guide the agent before an episode
ends without outweighing a catch or miss. A stronger `+0.1` / `-0.1` signal
can be selected by changing `near_reward` and `far_reward` in `src/config.py`.
Early stopping keeps the best moving-average checkpoint.

## Run it

```bash
uv sync
uv run python -m src.main
```

The included checkpoint at `weights/agent_pgm.pt` is loaded automatically.
To train a new agent first, set `train = True` in `src/main.py`; training
settings and output paths live in `src/config.py`.

## Project layout

```text
src/pong.py       # Game environment
src/model.py      # Policy network
src/loss.py       # REINFORCE loss
src/train.py      # Training loop
src/config.py     # Model, game, and training settings
tests/            # Test suite
```

Run the tests with `make test`, or all quality checks with `make check`.

## License

[MIT](LICENSE)

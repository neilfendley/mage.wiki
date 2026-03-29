# Training Pipeline

## Overview

The training pipeline follows the AlphaZero pattern:

1. **Generate data** — Play games (bot-vs-bot or human-vs-bot), record states and actions
2. **Train model** — Feed HDF5 data into PyTorch training loop
3. **Serve model** — Start Flask inference server with new weights
4. **Repeat** — New model plays better games, generating higher-quality data

## Step 1: Generate Training Data

### Bot-vs-Bot (ParallelDataGenerator)

```bash
make run-krenko
```

Or configure via `Mage.MageZero/config/krenko_config.yml`:

```yaml
player_a:
  deckPath: decks/UWTempo.dck
  type: mcts
  mcts:
    search_budget: 1000
    timeout_ms: 4000
    td_discount: 0.95

player_b:
  deckPath: decks/Standard-MonoG.dck
  type: minimax

training:
  games: 200
  threads: 4
  max_turns: 50
```

Output: HDF5 files in the configured `output_dir`.

### Human-vs-Bot (PlayerRecorder)

```bash
make run-server   # with RL data collection enabled
make run-client   # connect and play against any bot
```

Output: HDF5 files in `Mage.Server/rl_training_data/` after the game ends.

See [MANUAL_TEST.md](https://github.com/neilfendley/mage/blob/lh/human-game-recording/Mage.Tests/src/test/java/org/mage/test/AI/RL/MANUAL_TEST.md) for detailed instructions.

## Step 2: Train the Model

In the [MageZero](https://github.com/neilfendley/MageZero) repo:

```bash
# Place HDF5 files in data/{DECK_NAME}/ver{N}/training/
python -m magezero.train
```

### Model Architecture

```
Input: sparse feature indices (~200 active from 2M space)
    ↓
EmbeddingBag (2M → 512, sparse, mode='sum')
    ↓
LayerNorm → Dropout(0.5)
    ↓
Linear + ReLU (512 → 256)
    ↓
├→ policy_player    (256 → 128)
├→ policy_opponent  (256 → 128)
├→ policy_target    (256 → 128)
├→ policy_binary    (256 → 2)
└→ value            (256 → 1, tanh)
```

### Losses
- **Policy heads**: KL-divergence against MCTS visit distributions
- **Value head**: MSE against TD-discounted game outcomes
- **Optimizers**: SparseAdam for EmbeddingBag, Adam for dense layers

## Step 3: Serve the Model

```bash
cd MageZero
waitress-serve --host=127.0.0.1 --port=50052 --threads=6 magezero.server:app
```

The Java MCTS player connects to `localhost:50052` for policy/value predictions.

### API

**POST /evaluate**
- Input (msgpack): `{"indices": [int], "offsets": [int]}`
- Output (msgpack): `{"policy_player": [128], "policy_opponent": [128], "policy_target": [128], "policy_binary": [2], "value": float}`

**GET /healthz** — Health check

## HDF5 Data Format

```
/indices : int32 [NNZ]        — CSR sparse feature indices
/offsets : int64 [N+1]        — CSR row pointers (offsets[0]=0)
/row     : float32 [N, 132]   — [action(128), resultLabel, stateScore, isPlayer, actionType]
```

This format is written by both `LabeledStateWriter` (Java) and read by `dataset.py` (Python).

## TD-Discount

Value labels are computed by working backwards from the game outcome:

```
last state  → result (±1.0)
prev state  → 0.95 * result + 0.05 * state_score
prev prev   → 0.95 * (0.95 * result + ...) + 0.05 * state_score
```

This gives the model a smooth training signal — late-game states get labels close to the outcome, early-game states are more uncertain.

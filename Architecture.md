# Architecture

## System Overview

```
┌─────────────────────────────────────────────────────────────┐
│                        Java (XMage)                         │
│                                                             │
│  ┌───────────┐  ┌──────────────┐  ┌──────────────────────┐ │
│  │ GameImpl   │  │ HumanPlayer  │  │ ComputerPlayerMCTS2  │ │
│  │ (engine)   │  │ (recording)  │  │ (MCTS + NN search)   │ │
│  └─────┬─────┘  └──────┬───────┘  └──────────┬───────────┘ │
│        │               │                      │             │
│        │        ┌──────┴───────┐    ┌─────────┴──────────┐  │
│        │        │ GameRecorder │    │ StateEncoder        │  │
│        │        │ (interface)  │    │ ActionEncoder       │  │
│        │        └──────┬───────┘    │ PlayerRecorder      │  │
│        │               │            └─────────┬──────────┘  │
│        │        ┌──────┴───────┐              │             │
│        │        │PlayerRecorder│◄─────────────┘             │
│        │        └──────┬───────┘                            │
│        │               │                                    │
│        │        ┌──────┴────────────┐                       │
│        │        │LabeledStateWriter │──► .hdf5 files        │
│        │        └───────────────────┘                       │
│        │                                                    │
│  ┌─────┴──────────────────┐                                 │
│  │ RLTrainingDataCollector│  (onGameStart / onGameEnd)      │
│  └────────────────────────┘                                 │
└─────────────────────────────────────────────────────────────┘
          │                              ▲
          │ HTTP/msgpack                 │
          ▼                              │
┌─────────────────────────────────────────────────────────────┐
│                     Python (MageZero)                        │
│                                                             │
│  ┌────────────┐  ┌───────────┐  ┌────────────────────────┐ │
│  │ dataset.py │  │ train.py  │  │ server.py              │ │
│  │ (HDF5 →    │  │ (PyTorch  │  │ (Flask inference       │ │
│  │  tensors)  │  │  training)│  │  server)               │ │
│  └─────┬──────┘  └─────┬─────┘  └────────────────────────┘ │
│        │               │                                    │
│        └───────┬───────┘                                    │
│                │                                            │
│         ┌──────┴──────┐                                     │
│         │   Net       │  EmbeddingBag(2M→512) → 256 hidden  │
│         │  (model)    │  → 4 policy heads + 1 value head    │
│         └─────────────┘                                     │
└─────────────────────────────────────────────────────────────┘
```

## Module Dependencies

```
Mage (core)
├── GameRecorder interface
├── Player.getRecorder() / setRecorder()
├── RLTrainingDataCollector (DataCollector)
│
├── Mage.Player.AI
│   ├── StateEncoder, ActionEncoder, LabeledState
│   ├── LabeledStateWriter (HDF5)
│   └── PlayerRecorder (implements GameRecorder)
│       └── GameRecorder.Factory registration
│
├── Mage.Player.AI.RL
│   ├── ComputerPlayerMCTS2 (MCTS + NN)
│   ├── RemoteModelEvaluator (HTTP client)
│   └── MCTSNode2 (tree search)
│
├── Mage.Player.Human
│   └── HumanPlayer (recorder hooks, no AI dependency)
│
├── Mage.MageZero
│   └── ParallelDataGenerator (bot-vs-bot self-play)
│
└── Mage.Server
    └── Loads plugins, runs games, hosts client connections
```

## Data Flow

### Self-Play (bot-vs-bot)
```
ParallelDataGenerator
  → creates MCTS2 players with StateEncoders
  → runs games in parallel threads
  → MCTS search at each decision → state/action recorded
  → TD-discount applied post-game
  → LabeledStateWriter → .hdf5 files
```

### Human Recording (human-vs-bot)
```
RLTrainingDataCollector.onGameStart()
  → detects human player with AI opponent
  → creates PlayerRecorder via GameRecorder.Factory
  → attaches to HumanPlayer

During gameplay:
  HumanPlayer.priority/chooseUse/chooseTarget/activateAbility
    → recorder.capturePreDecisionState() (before decision)
    → recorder.record*() (after decision)

RLTrainingDataCollector.onGameEnd()
  → recorder.writeRLData() → .hdf5 file
```

### Training
```
.hdf5 files (CSR sparse format)
  → dataset.py loads into RAM, creates DataLoader
  → train.py: SparseAdam + Adam, KL-div + MSE losses
  → model.pt.gz checkpoint

Serving:
  → server.py loads model, serves via Flask/Waitress
  → HTTP POST /evaluate: indices+offsets → policy+value
  → Java RemoteModelEvaluator queries at each MCTS leaf
```

## Key Design Decisions

- **Sparse hashed features** — Game states encoded as ~200 active features in a 2M-dimensional space via feature hashing. Avoids explicit feature engineering.
- **Deck-local models** — Each deck gets its own hidden layer and policy heads. Shared embedding could enable cross-deck learning (future work).
- **GameRecorder interface** — Decouples recording from player implementation. HumanPlayer depends only on core Mage, not AI modules.
- **Factory pattern for recorder creation** — Core/server code creates recorders without importing AI classes, via `GameRecorder.Factory` registered by `PlayerRecorder`'s static initializer.
- **Two-player only** — RL recording restricted to 1v1 games, matching the StateEncoder's single-opponent design.

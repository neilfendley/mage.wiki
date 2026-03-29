# Getting Started

## Prerequisites

- **Java 17+** (24 works with the included `.mvn/jvm.config` flags)
- **Maven 3.9+**
- **Python 3.10+** with PyTorch (for training pipeline — see [MageZero repo](https://github.com/neilfendley/MageZero))

## Build

```bash
git clone https://github.com/neilfendley/mage.git
cd mage
mvn clean install -DskipTests
```

## Run the Server & Client

From the project root:

```bash
# Terminal 1: start the server with RL data collection
make run-server

# Terminal 2: start the client
make run-client
```

Connect to `localhost:17171` in the client UI.

The `--add-opens` JVM flags needed for Java 17+ are configured automatically via `.mvn/jvm.config`.

## Run Bot-vs-Bot Training Data Generation

```bash
make run-krenko
```

This runs `KrenkoMain`, which plays MCTS vs minimax across multiple deck matchups and generates HDF5 training data.

## Run Tests

```bash
# All RL recording tests
mvn test -pl Mage.Tests -Dtest="HumanRecordingTest"

# All RL validation tests
mvn test -pl Mage.Tests -Dtest="MCTSDeckValidationTest"
```

## Project Structure

| Directory | What it contains |
|-----------|-----------------|
| `Mage/` | Core game engine (rules, zones, abilities, turns) |
| `Mage.Sets/` | 30,000+ individual card implementations |
| `Mage.Server/` | Game server |
| `Mage.Client/` | Swing GUI client |
| `Mage.Server.Plugins/` | AI players, game modes, tournaments |
| `Mage.MageZero/` | Self-play data generation pipeline |
| `Mage.Tests/` | Tests + experiment runners |

## Troubleshooting

- **Port 17171 already in use**: `lsof -ti :17171 | xargs kill`
- **SQLite native library error on Apple Silicon**: `Mage.Server/pom.xml` has `sqlite-jdbc` version `3.42.0.0` for aarch64 support
- **JavaFX errors (prism_es2/prism_sw)**: Non-fatal on Apple Silicon; client works without the embedded browser

## Next Steps

- See [[Training Pipeline]] for how to train a model
- See [[Architecture]] for system design details
- See [[Roadmap]] for project priorities

<p align="center">
  <img src="docs/assets/quail-logo.svg" alt="Quail logo" width="112">
</p>

<h1 align="center">Quail</h1>

<p align="center">
  <b>A fast engine for AI functions in SQL</b><br>
  from the <a href="https://fsdatalab.github.io/">Full Stack Data Lab</a> at CMU
</p>

<p align="center">
  <a href="https://pypi.org/project/quail-engine/"><img src="https://img.shields.io/pypi/v/quail-engine" alt="PyPI"></a>
  <a href="https://crates.io/crates/quail-engine"><img src="https://img.shields.io/crates/v/quail-engine" alt="crates.io"></a>
  <a href="https://fsdatalab.github.io/quail/docs"><img src="https://img.shields.io/badge/docs-fsdatalab.github.io%2Fquail-blue" alt="Docs"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green" alt="License: MIT"></a>
</p>

Quail runs SQL with AI functions. An AI function, such as
`AI.IF`, sends a row's text to a model and returns the model's answer.
Quail is an [Apache DataFusion](https://datafusion.apache.org) extension:
we use DataFusion to parse, plan, and run the rest of the SQL.

[Documentation](https://fsdatalab.github.io/quail/docs) |
[Mac quickstart](docs/apple-silicon-mlx.md) |
[QUAIL-B](https://github.com/fsdatalab/quail-bench) |
[When to use Quail](https://fsdatalab.github.io/quail/docs/when-to-use)

## Run Quail Server on Apple Silicon

Quail selects native Splash on Apple Silicon and Quail on CUDA. The same Arrow Flight client submits SQL to either server. The Mac needs no vLLM, Torch or Modal installation.

Install `uv`, Rust, Xcode Command Line Tools, [Splash 1.8.0 and the model files](docs/apple-silicon-mlx.md). The default profile uses Qwen4 oQ6e with a DFlash2 draft on a 64 GB M5 Pro.

```bash
git clone https://github.com/xdanny/quail-mlx.git
cd quail-mlx
tools/bench --check
tools/serve
```

The check prepares the checkpoint and validates the tokenizer. The server listens on `127.0.0.1:50051`. It loads weights on the first AI query and keeps one engine warm across clients. Free memory before running inference. Qwen4 used about 40 GB on the benchmark Mac.

Run the benchmark from the checkout in a second terminal. The first command only asks the server to explain the queries. The second runs inference.

```bash
tools/bench server --plan-only
tools/bench server --rows 24
```

Use `.venv-server/bin/python` for the client after running the benchmark. The server supplies the model, device and backend.

```python
import pyarrow as pa
import quail

reviews = pa.table({
    "id": ["r1", "r2"],
    "body": ["I loved the ending.", "The music was too loud."],
})
with quail.Session.connect() as session:
    session.register("reviews", reviews, id_col="id")
    sql = """SELECT r.id FROM reviews r
             WHERE AI.IF(PROMPT('Does the review discuss the ending? {0}', r.body))"""
    run = session.sql(sql).submit()
    print(run.result().collect().to_pylist())
    print(run.report())
```

Quail Server selects Splash from the device when you run `quail-server --model qwen4-35b-oq6e-mtp --device apple-m5-pro-64gb`. Python makes the same choice for local SQL.

```python
import quail

config = quail.EngineConfig(model="qwen4-35b-oq6e-mtp", device="apple-m5-pro-64gb")
assert config.backend == "splash"
```

## Choose a target

| Task | Command |
| --- | --- |
| Start Quail Server on a Mac | `tools/serve splash --lanes 8 --kv auto` |
| Start Quail Server on an H100 | `tools/serve cuda --device h100-sxm` |
| Benchmark either server | `tools/bench server --endpoint grpc://127.0.0.1:50051 --rows 24` |
| Run a local benchmark in one process | `tools/bench splash --rows 24` |
| Run a local quail-b query | `tools/bench --query IMDB-4 --sf 0.1` |
| Preview a cloud submission | `tools/bench modal --query IMDB-4 --dry-run` |

The launchers select dependencies from `uv.lock`. The client uses `.venv-server`, Splash uses `.venv-splash`, CUDA uses `.venv-cuda`, and Modal uses `.venv-modal`. Local quail-b runs and Modal submissions require access to the private quail-b repository. Modal runs benchmark jobs on cloud GPUs. The Flight client works with a running Quail Server.

Run only one engine per checkpoint. Stop the native server before starting an in-process benchmark on the same weights. Splash isolates KV per model region by default (`QUAIL_SPLASH_ISOLATE_QUERIES=1`) and disables persistent KV by default (`QUAIL_SPLASH_MAX_CACHE_DISK=0`).

### Compare quail-b runs

Run the same query IDs at the same scale factor with the same reference collection. The [Mac guide](docs/apple-silicon-mlx.md) covers checkpoint setup and comparison limits.

```bash
tools/bench --query IMDB-4 --sf 0.1 --output-dir results/mac
tools/bench cuda --model qwen4-35b-a3b-fp8 --query IMDB-4 --sf 0.1
tools/bench modal --model qwen4-35b-a3b-fp8 --query IMDB-4 --sf 0.1
```

Each run reports query time, `input_tokens_per_second` and `$/query` without model startup. The Mac command writes `manifest.json`, `splash/run.json`, `splash/measurements.parquet` and `measurements.parquet` under `results/mac/`. CUDA and Modal use `quail/` for the backend results.

## AI functions

| Function | Returns |
| --- | --- |
| `AI.IF` | `TRUE` when the model answers yes; use it in a filter or a join |
| `AI.SCORE` | A number from 0 to 1; a higher number is a stronger yes |
| `AI.CLASSIFY` | The one label the model chooses from your list |
| `AI.EXTRACT` | Each question's answer, as text copied from the document |
| `AI.EXTRACT_SPAN` | The position of each `AI.EXTRACT` answer in the document |
| `AI.MAP` | Open-ended text: the model's answer to your instruction, up to a token limit |
| `AI.SAE_FEATURES` | The model's strongest internal features for the prompt |

Splash supports `AI.IF` (including joins), `AI.CLASSIFY`, `AI.EXTRACT`,
`AI.EXTRACT_SPAN`, and `AI.MAP`. Splash refuses `AI.SCORE` and `AI.SAE_FEATURES`.

The [SQL reference](https://fsdatalab.github.io/quail/docs/user-guide/sql)
describes each function. The model decides which functions you can use;
[Supported models and GPUs](https://fsdatalab.github.io/quail/docs/user-guide/models)
lists the models and the GPU each one needs. They include Qwen3, Qwen3.5
(4B, 9B, and 27B), Qwen3.6, Qwen3.8, and LFM2, and Base Labs' decision
models mammoth-1 and elephant-1. mammoth-1 and elephant-1 are fine-tunes
of Qwen3.5 27B and 9B, and run `AI.IF` filters, `AI.SCORE`, and
`AI.CLASSIFY` on H100 and B200.

## Rust

A Rust program adds the `quail-engine` crate and calls `quail::Session`.
A program with its own DataFusion session adds Quail's AI functions to
the session.
[Use Quail from Rust](https://fsdatalab.github.io/quail/docs/contributing#use-quail-from-rust)
shows both.

## Contributing

[Report a bug](https://github.com/fsdatalab/quail/issues) on GitHub.
Follow the
[developer guide](https://fsdatalab.github.io/quail/docs/contributing)
to contribute to Quail; the guide says how to build from source and
which checks to run.

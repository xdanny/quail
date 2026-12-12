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

## Apple Silicon (MLX / Splash / oMLX)

[xdanny/quail-mlx](https://github.com/xdanny/quail-mlx) runs SQL with native Splash 1.8.0 or a local oMLX HTTP server. The example uses `Qwen/Qwen4-35B-A3B` (3B active parameters per token), quantized for MLX.

- **Qwen4 oQ6e** passed end-to-end testing with `incoai/Qwen4-35B-A3B-DFlash2`, BF16 activations, NVFP4 KV and INT8 cached states.
- **Inkling 2 Mini** passed SQL planning only. Its Splash draft is `incoai/Inkling-2-Mini-DFlash2`. Splash selects INT8 KV for Inkling on the M5 Pro.

```bash
git clone https://github.com/xdanny/quail-mlx.git
cd quail-mlx
uv python install 3.12
tools/build.sh --python 3.12 --no-dev
```

[Install the checkpoint, tokenizer, draft and Splash](docs/apple-silicon-mlx.md)
first. Qwen4 used about 40 GB on the benchmark Mac. Unload it from oMLX before running Splash on a 64 GB Mac. Run the example with `.venv/bin/python`.

```python
import pyarrow as pa
import quail

reviews = pa.table({
    "id": ["r1", "r2"],
    "body": ["I loved the ending.", "The music was too loud."],
})
config = quail.EngineConfig(
    backend="splash", model="qwen4-35b-oq6e-mtp", device="apple-m5-pro-64gb"
)
with quail.Session(config=config) as session:
    session.register("reviews", reviews, id_col="id")
    sql = """SELECT r.id FROM reviews r
             WHERE AI.IF(PROMPT('Does the review discuss the ending? {0}', r.body))"""
    result = session.sql(sql).run()
    print(result.report)
    print(result.collect().to_pylist())
```

Already sharing the model with other apps? Run `omlx serve --base-path ~/.omlx --headless`
if the server is stopped and select `backend="omlx"` in the same example.
For NVIDIA hardware, see the [upstream CUDA quickstart](https://fsdatalab.github.io/quail/docs/user-guide/quickstart).

## Choose a benchmark

Run one command at a time from the checkout. The ticket benchmark uses synthetic data. Add `--plan-only` to check the SQL and tokenizer without loading weights.

| Target | Command |
| --- | --- |
| Share a running oMLX server | `.venv/bin/python -m bench omlx --lanes 4` |
| Start native Splash after unloading other models | `.venv/bin/python -m bench splash --lanes 8 --kv auto` |
| Run Quail on a local H100 | `.venv/bin/python -m bench cuda --device h100-sxm` |
| Preview a cloud submission | `.venv/bin/python -m bench modal --query IMDB-4 --dry-run` |

The MLX commands need neither vLLM nor Modal. For local CUDA, build with `tools/build.sh --no-dev --extra cuda`. Add `--group benchmark` to either build for quail-b, then append `--query IMDB-4 --sf 0.1` to a local command. The full development build (`tools/build.sh`) includes the Modal CLI and test dependencies. Remove `--dry-run` to submit to Modal with a configured account.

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

The Mac backends support `AI.IF` (including joins), `AI.CLASSIFY`, `AI.EXTRACT`,
`AI.EXTRACT_SPAN`, and `AI.MAP`.

The [SQL reference](https://fsdatalab.github.io/quail/docs/user-guide/sql)
describes each function. The model decides which functions you can use;
[Supported models and GPUs](https://fsdatalab.github.io/quail/docs/user-guide/models)
lists the models and the GPU each one needs. They include Qwen3, Qwen3.5
(4B, 9B, and 27B), Qwen3.6, Qwen3.8, and LFM2, and Base Labs' decision
models mammoth-1 and elephant-1. mammoth-1 and elephant-1 are fine-tunes
of Qwen3.5 27B and 9B, and run `AI.IF` filters, `AI.SCORE`, and
`AI.CLASSIFY` on H100 and B200.

## Quail Server

[Quail Server](https://fsdatalab.github.io/quail/docs/user-guide/server)
runs your queries on a remote GPU. Start `quail-server` on the GPU
machine, and pass its address as `endpoint` when you create the session.
The server keeps a submitted query running after the client disconnects.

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

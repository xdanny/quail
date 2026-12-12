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

Run only one Splash engine at a time on Apple Silicon. Stop any open model before starting an in-process benchmark or switching between `qwen4-35b-oq6e-mtp` and `inkling-2-mini-native`. Splash isolates KV per model region by default (`QUAIL_SPLASH_ISOLATE_QUERIES=1`) and disables persistent KV by default (`QUAIL_SPLASH_MAX_CACHE_DISK=0`).

### Compare quail-b runs

Run the same query IDs at the same scale factor with the same reference collection. The [Mac guide](docs/apple-silicon-mlx.md) covers checkpoint setup and comparison limits.

```bash
tools/bench --query IMDB-4 --sf 0.1 --output-dir results/mac
tools/bench cuda --model qwen4-35b-a3b-fp8 --query IMDB-4 --sf 0.1
tools/bench modal --model qwen4-35b-a3b-fp8 --query IMDB-4 --sf 0.1
```

Each run reports query time, `input_tokens_per_second` and `$/query` without model startup. The Mac command writes `manifest.json`, `splash/run.json`, `splash/measurements.parquet` and `measurements.parquet` under `results/mac/`. CUDA and Modal use `quail/` for the backend results.

## Benchmarks

Quail measured eight workloads across three local configurations without model startup:

1. **Mac M5 Pro 64 GB (`qwen4-35b-oq6e-mtp`)** — native Splash 1.8.0 (`splash serve-native`), 8 concurrent lanes, `nvfp4` KV, `bf16` activations, `int8` cached recurrent states, DFlash2 speculative draft, 40.6 GB memory cap (`$0.00/query` local hardware).
2. **RTX 5090 32 GB (`Qwen4-35B-A3B-UD-Q6_K_XL`)** — Strata 0.2.29 CUDA 13 (`engine 0.1.77`), 2 CUDA slots, `int8` KV, 32,768 resident KV tokens with 8.94 GiB of experts paged in host RAM (`$0.00/query` local hardware).
3. **Mac M5 Pro 64 GB (`inkling-2-mini-native`)** — native Splash 1.8.0, 8 concurrent lanes, `int8` KV, `bf16` activations, `inkling-2-mini-dflash2` draft, 28.0 GB memory cap (`$0.00/query` local hardware).

<p align="center">
  <img src="docs/assets/splash-vs-cuda-benchmarks.svg" alt="Apple Silicon Splash versus RTX 5090 CUDA benchmarks" width="980">
</p>

### Latency, throughput, and KV regret

KV regret, defined as `100 * (fresh_tokens - minimum_tokens) / fresh_tokens`, measures the share of forward-pass tokens recomputed beyond an ideal infinite-KV prefix trie. Every row below excludes model startup and reports `$0.00/query` on local hardware.

| Workload | Operator | Mac Splash `qwen4-35b-oq6e-mtp` | RTX 5090 CUDA `Qwen4-35B-Q6_K_XL` | Mac Splash `inkling-2-mini-native` | `Qwen4-35B` speedup (Mac vs 5090) |
| --- | --- | --- | --- | --- | --- |
| `tickets-24` filter | `AI.IF` (24 rows) | `0.83 s` · `2,639.3 tok/s` | `12.67 s` · `171.6 tok/s` | `2.54 s` · `580.6 tok/s` | **Mac 15.2x faster** |
| `tickets-24` map | `AI.MAP` (24 rows) | `1.67 s` · `1,170.4 tok/s` | `13.85 s` · `141.4 tok/s` | `6.16 s` · `192.8 tok/s` | **Mac 8.3x faster** |
| `SALES-5` (`sf0.1`) | `AI.SCORE` (225 calls -> top 25) | `112.97 s` · `2,575.9 tok/s` · `2.17%` regret | `215.69 s` · `1,348.0 tok/s` | `148.03 s` · `1,798.4 tok/s` · `2.60%` regret | **Mac 1.91x faster** |
| `SALES-7` (`sf0.1`) | `AI.MAP` + `STARTS_WITH` (225 calls) | `137.61 s` · `2,057.4 tok/s` · `2.14%` regret | `240.29 s` · `1,178.2 tok/s` | `206.47 s` · `1,250.2 tok/s` · `2.68%` regret | **Mac 1.75x faster** |
| `CUAD-1` (`sf0.1`) | `AI.EXTRACT` (45 contracts) | `138.23 s` · `2,464.6 tok/s` · `0.38%` regret | `105.40 s` · `3,230.7 tok/s` | `253.11 s` · `1,443.2 tok/s` · `1.11%` regret | **5090 1.31x faster** |
| `CUAD-11` (`sf0.1`) | `AI.CLASSIFY` (45 contracts) | `130.98 s` · `2,603.7 tok/s` · `0.33%` regret | `95.64 s` · `3,570.1 tok/s` | `214.04 s` · `1,708.7 tok/s` · `0.38%` regret | **5090 1.37x faster** |
| `CUAD-15` (`sf0.1`) | `AI.IF` filter -> `AI.EXTRACT` | `136.48 s` · `3,349.5 tok/s` · `0.44%` regret | `132.87 s` · `3,434.5 tok/s` | `382.27 s` · `1,644.0 tok/s` · `42.13%` regret | **1.03x tie** |
| `CUAD-14` (`sf0.1`) | `AI.IF` filter -> `AI.IF` join | `145.34 s` · `28,947.1 tok/s` · `4.73%` regret | `1,090.59 s` · `4,242.5 tok/s` | `1,074.88 s` · `1,997.9 tok/s` · `80.53%` regret | **Mac 7.50x faster** |
| **Total suite** | **All 8 workloads** | **`804.11 s`** | **`1,907.01 s`** | **`2,287.47 s`** | **Mac 2.37x faster** |

Three hardware and execution mechanisms drive the latency gap across workloads:

- **Unified memory and `head_tokens` state reuse dominate multi-step joins.** On `CUAD-14`, 64 GB unified memory keeps `qwen4-35b-oq6e-mtp` Gated DeltaNet states resident at exact document boundaries (`3,836,576` cached tokens out of `4,207,135` prompt tokens, `4.73%` KV regret), finishing in `145.34 s` (`28,947.1 input_tok/s`). On the 32 GB RTX 5090, `Qwen4-35B` occupies `31.4 GiB` VRAM and spills contract KV across the 33-clause join (`675,840` cached tokens out of `4,626,852` prompt tokens), taking `1,090.59 s`.
- **Zero-decode `score_tokens` and 8-lane DFlash2 speculation accelerate medium-length tables.** Splash evaluates `AI.IF` and `AI.SCORE` in one prefill pass with `logical_max_output_tokens=0` and runs DFlash2 speculative decoding across 8 lanes on `AI.MAP`, outrunning 2-slot Strata HTTP decoding by `1.75x–1.91x` on `SALES-5` and `SALES-7` and by `8.3x–15.2x` on 24-row batches.
- **Discrete tensor cores lead on single-pass long-contract prefill.** On `CUAD-1` and `CUAD-11`, where each 8k–16k-token contract runs once without cross-operator reuse, RTX 5090 finishes `1.31x–1.37x` faster than M5 Pro (`95.64–105.40 s` versus `130.98–138.23 s`).

### Ground-truth correctness parity

QUAIL-B scored all three configurations against saved `qwen3-32b-fp8` reference collection `gt_349c059f13738eaeb76d230361f3c219` (`SALES-7` filters free-form `AI.MAP` text and carries no reference label).

| Workload | Metric | Mac Splash `qwen4-35b-oq6e-mtp` | RTX 5090 CUDA `Qwen4-35B-Q6_K_XL` | Mac Splash `inkling-2-mini-native` |
| --- | --- | --- | --- | --- |
| `tickets-24` filter | Exact row match (24 rows) | `100.0%` (`24/24`) | `100.0%` (`24/24`) | `100.0%` (`24/24`) |
| `SALES-5` (`sf0.1`) | Precision@25 / top-5 true commits | `100.0%` (`5/5` exact top commits) | `100.0%` (`5/5` exact top commits) | `100.0%` (`5/5` exact top commits) |
| `CUAD-11` (`sf0.1`) | Governing-law label accuracy | `93.33%` (`42/45`) | `95.56%` (`43/45`) | `93.33%` (`42/45`) |
| `CUAD-14` (`sf0.1`) | Filter accuracy / overall answer accuracy / output F1 | `95.56%` / `76.47%` / `0.618` | `93.33%` / `81.41%` / `0.618` | `86.67%` / `81.90%` / `0.437` |
| `CUAD-1` (`sf0.1`) | Governing-law span token F1 / output F1 | `0.437` / `1.000` | `0.443` / `1.000` | `0.353` / `1.000` |
| `CUAD-15` (`sf0.1`) | Filter accuracy / expiration span token F1 | `77.78%` / `0.267` | `80.00%` / `0.224` | `64.44%` / `0.345` |
| `SALES-7` (`sf0.1`) | `price:` objection rows returned | `42` rows | `35` rows | `42` rows |

Splash's `DocumentCopyMaskProvider` constrains every generated `AI.EXTRACT` token to contiguous document substrings, avoiding unconstrained mid-word truncation on `CUAD-15` (`0.267` and `0.345` span token F1 on Splash versus `0.224` on unconstrained HTTP decoding).

## AI functions

| Function | Returns |
| --- | --- |
| `AI.IF` | `TRUE` when the model answers yes; use it in a filter or a join |
| `AI.SCORE` | A number from 0 to 1; a higher number is a stronger yes |
| `AI.CLASSIFY` | The one label the model chooses from your list |
| `AI.EXTRACT` | Each question's answer, as text copied from the document |
| `AI.EXTRACT_SPAN` | The position of each `AI.EXTRACT` answer in the document |
| `AI.MAP` | Open-ended text: the model's answer to your instruction, up to a token limit |
| `AI.PARSE_DOCUMENT` | Stored text from a PDF, extracted in Rust DataFusion with no model |
| `AI.PDF_PAGES` | Each page of a PDF rendered as a PNG image in Rust DataFusion |
| `AI.IMAGE` | A PNG or JPEG shrunk on CPU to a maximum longest edge |
| `AI.SAE_FEATURES` | The model's strongest internal features for the prompt |

Splash runs `AI.IF` (filters, negations, and joins), `AI.SCORE`
(single-table, two-table, and score joins), `AI.CLASSIFY` (including
label probabilities), `AI.EXTRACT`, `AI.EXTRACT_SPAN`, and `AI.MAP`
(including predicates on mapped or extracted answers). DataFusion runs
`AI.PARSE_DOCUMENT`, `AI.PDF_PAGES`, and `AI.IMAGE` directly on CPU with
no model. Splash refuses `AI.SAE_FEATURES`.

The [SQL reference](https://fsdatalab.github.io/quail/docs/user-guide/sql)
describes each function. The model decides which functions you can use;
[Supported models and GPUs](https://fsdatalab.github.io/quail/docs/user-guide/models)
lists the models and the GPU each one needs. They include Qwen3, Qwen3.5
(4B, 9B, and 27B), Qwen3.6, Qwen3.8, and LFM2, and Base Labs' decision
models mammoth-1 and elephant-1. mammoth-1 and elephant-1 are fine-tunes
of Qwen3.5 27B and 9B, and run `AI.IF` filters, `AI.SCORE`, and
`AI.CLASSIFY` on H100 and B200.

## Limitations

- **`AI.SAE_FEATURES` and custom CUDA kernels.** `QuailBackend` runs a custom CUDA executor built on PyTorch, Triton paged-KV kernels, FlashAttention 4, and DeepGEMM. Porting `QuailBackend` directly to MLX would require rewriting custom CUDA kernels in Metal, whereas Apple Silicon uses native Splash (`splash serve-native`) over protocol 18 instead. Protocol 18 returns final-layer vocabulary logits and generated tokens, not intermediate transformer hidden states, so Splash refuses `AI.SAE_FEATURES` (`sae_features_needs_quail_backend`). Bundled Apple Silicon models also include no Sparse Autoencoder weights.
- **Row-level preconditions and `OR` short-circuiting.** Splash lowers each model region to one `RequestExecution` operator rather than `QuailBackend`'s per-row demand-propagation graph. Splash refuses `CASE WHEN` preconditions over AI columns (`precondition_needs_quail_backend`) and `OR` predicates combining `AI.IF` (`or_filter_needs_quail_backend`).
- **Image inputs inside model prompts.** DataFusion evaluates `AI.PARSE_DOCUMENT`, `AI.PDF_PAGES`, and `AI.IMAGE` on Apple Silicon, and Splash queries can read PDF text returned by `AI.PARSE_DOCUMENT`. Passing raw images or `AI.IMAGE` / `AI.PDF_PAGES` columns directly into a model call requires a CUDA vision model (`splash reads no image documents`), because `SplashClient` currently submits token IDs without `image_pixels`.
- **Specialized architectures and multi-GPU execution.** Bidirectional encoder models (`mammoth-1`, `elephant-1`), diffusion canvas models (`d1-*`), and multi-GPU data parallelism (`gpus > 1`) run on CUDA `QuailBackend` only. Splash runs causal and hybrid Gated DeltaNet models on one Apple Silicon unified-memory engine (`gpus = 1`).
- **Single-engine locking and unified memory.** One `qwen4-35b-oq6e-mtp` instance reserves about 40.6 GB of Metal memory on a 64 GB Mac, and `inkling-2-mini-native` reserves 28.0 GB. Quail acquires a host-wide Splash lock and checks active weight shards across all registered Splash checkpoints, refusing to boot a second Splash model (such as `inkling` alongside `qwen4`) while another engine holds weights open.
- **Cross-platform precision and span boundaries.** Apple Silicon configurations run quantized MLX weights (such as 6.67-bit `qwen4-35b-oq6e-mtp`) with `nvfp4` or `int8` KV and `int8` cached recurrent states by default, whereas CUDA configurations such as `qwen4-35b-a3b-fp8` run FP8 weights with BF16 KV. Near-tied token scores can flip across quantizations, and Splash's copy-trie mask on `AI.EXTRACT` can stop at a different valid span boundary from CUDA's unrestricted top-1 stop heuristic. Users can set `QUAIL_SPLASH_KV_FORMAT=bf16` and `QUAIL_SPLASH_CACHED_STATES=exact` for tighter cold-versus-warm agreement on Qwen4.
- **Platform boundary.** Native Splash 1.8.0 requires Apple Silicon and macOS 26.4 or newer. Linux and Windows NVIDIA hosts run CUDA engines rather than Splash, even when `mlx[cuda]` is available, because `splash serve-native` targets Apple's Metal runtime.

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

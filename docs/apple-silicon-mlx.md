# Run Quail on Apple Silicon

Quail Server runs SQL on your Mac and sends token IDs to native Splash. The Mac needs no CUDA, vLLM or Modal account. A client submits the same SQL over Arrow Flight whether the server runs Splash or CUDA.

**Load one Qwen4 instance at a time on a 64 GB Mac.** One instance used about 40.5 GB of Metal memory on the test M5 Pro. Stop other inference processes before the first AI query. You can start the server and explain queries without loading weights.

## Start the server and connect

Install the runtime and checkpoint below. Run the server from the checkout.

```bash
tools/bench --check
tools/serve splash --kv auto --lanes 8
```

`tools/serve` uses Splash by default. Quail loads the model on the first AI query and keeps it warm for later clients. The server listens on `127.0.0.1:50051` and saves submitted queries and results under `quail-server-data/`. Use `--listen` and `--data` to change the address and storage directory.

The installed server also selects Splash automatically from the device.

```bash
quail-server --model qwen4-35b-oq6e-mtp --device apple-m5-pro-64gb
```

Run only one server. Start the client in another terminal from the same checkout.

```bash
tools/bench server --plan-only
tools/bench server --rows 24
```

The first command uploads synthetic tickets and asks Quail Server to explain both queries. The second runs a warmup and a measurement. The Flight timer covers SQL submission through row download and subtracts reported model startup when the server omits preparation timings. Detailed reports supply the query timings directly. Both paths exclude table upload and report retrieval. The client removes its temporary tables after each pass.

The server queues SQL queries one at a time. `--lanes` limits concurrent requests to Splash within a query. The engine can offer fewer lanes. Check `max_num_seqs` and `kv_format` in the benchmark output for the effective settings. Set KV and lanes on the server when it starts.

Connect from Python with `.venv-server/bin/python` after the first client command.

```python
import quail

with quail.Session.connect("grpc://127.0.0.1:50051") as session:
    print(session.config)
    print(session.sql("SELECT 1").collect())
```

Pass another server’s Flight address to `Session.connect()` or `tools/bench server --endpoint`. Set `QUAIL_SERVER_TOKEN` on both sides to require a token. Keep the listener on loopback or use a secure tunnel. The server sends unencrypted traffic.

## Install Quail and choose a checkpoint

Use `uv` and Python 3.12. Native Splash 1.8.0 requires Apple Silicon and macOS 26.4 or newer. The examples use the bundled `apple-m5-pro-64gb` planning profile. Quail reads the selected device profile without probing the host. Copy the profile under `quail/specs/data/devices/` for another Mac. Set `splash_memory_bytes` and `splash_max_concurrent`, then list `splash_kv_formats` in preference order. Quail chooses the first format the model also lists. The M5 Pro profile chooses NVFP4 for Qwen4 oQ6e and INT8 for Inkling. Native CUDA uses BF16 KV.

```bash
git clone https://github.com/xdanny/quail-mlx.git
cd quail-mlx
tools/bench --check
```

The launcher uses `uv.lock` to create or update `.venv-splash` with Python 3.12. The first build needs `rustup` and Xcode Command Line Tools. The check imports the Splash protocol, validates the tokenizer and prepares the local assembly without starting inference. The first check can report a missing tokenizer. Download the matching files below and repeat the check.

Keep checkpoints under `~/.quail/models/<name>` and drafts under `~/.quail/drafts/<draft>`, or use an assembly already prepared in Splash's macOS models directory (`~/Library/Application Support/Splash/models/.resolved`). Pass `--models-dir /path/to/models` to use another directory. Quail looks for a sibling `drafts` directory and also checks `~/.quail/drafts/`.

### Qwen4-35B-A3B

Qwen's 35B mixture-of-experts backbone activates about 3B parameters per token. It has 30 Gated DeltaNet recurrent layers and 10 Qwen Sparse Attention layers, plus a 20B n-gram embedding table and a 2B multi-token prediction (MTP) module. [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)

The local spec `qwen4-35b-oq6e-mtp` uses `Qwen4-35B-A3B-oQ6e-mtp`. Its backbone averages 6.665 bits per weight. The weights occupy 45.4 GiB on disk. [MLX model card](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ6e-mtp)

Download the weights, Qwen's compatible JSON tokenizer, and the draft. Splash uses `incoai/Qwen4-35B-A3B-DFlash2` for block-diffusion drafting and bypasses the built-in one-token MTP head. Inco AI fine-tuned the earlier `RadixArk/Qwen4-35B-A3B-Dflash2` draft on long-context data. [Draft model card](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2)

```bash
model_dir="$HOME/.quail/models/qwen4-35b-oq6e-mtp"
.venv-splash/bin/hf download mlx-community/Qwen4-35B-A3B-oQ6e-mtp \
  --revision 4d0d781bd280aa98bddad170406e1837d10f01ce --local-dir "$model_dir"
.venv-splash/bin/hf download Qwen/Qwen4-35B-A3B --include 'tokenizer-compat/*' \
  --revision c93e56b88723044caa5fb44d752795e41f7a0cc8 --local-dir "$model_dir"
.venv-splash/bin/hf download incoai/Qwen4-35B-A3B-DFlash2 \
  --revision c5a9152602aa9af9165e518f1df3aa09688217fe \
  --local-dir "$HOME/.quail/drafts/qwen4-35b-dflash2"
test -s "$model_dir/tokenizer-compat/tokenizer.json"
```

### Inkling 2 Mini

`inkling-2-mini-native` occupies about 19 GiB on disk and includes a root `tokenizer.json`. Allow 32 GB or more of unified memory as a starting budget. Native Splash selects `int8` KV on the M5 Pro. You can override it with `bf16`. Splash rejects `nvfp4` outside the Qwen4-35B-A3B family. Supply `incoai/Inkling-2-Mini-DFlash2` or let Splash select a cached family draft. [Inkling weights](https://huggingface.co/thinkingmachines/Inkling-2-Mini) · [Inkling draft](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2)

```bash
.venv-splash/bin/hf download thinkingmachines/Inkling-2-Mini \
  --local-dir "$HOME/.quail/models/inkling-2-mini-native"
.venv-splash/bin/hf download incoai/Inkling-2-Mini-DFlash2 \
  --local-dir "$HOME/.quail/drafts/inkling-2-mini-dflash2"
tools/bench --model inkling-2-mini-native --check
```

Each bundled model specifies its own draft. Set `QUAIL_SPLASH_DRAFT_MODEL` only for a custom draft.

## Install native Splash

Quail needs the engine and Python modules from the same Splash 1.8.0 installation. [Splash 1.8.0 release](https://github.com/incoai/splash/releases/tag/1.8.0)

```bash
brew install incoai/tap/splash
tools/bench --check
```

Use the linked 1.8.0 release if Homebrew supplies another version. Set `QUAIL_SPLASH_ROOT` to the directory containing `engine/`, `python/`, `install/`, and `server/`.

## Run the SQL examples

Run the example with `.venv-server/bin/python` against a running Quail Server. Use a fresh server where the table names `tickets` and `policies` are free. The first AI query loads the model on the server.

```python
import pyarrow as pa
import quail

tickets = pa.table({
    "id": ["t1", "t2"],
    "body": ["Order A17 arrived broken. I want a refund.",
             "Order B42 is late. Where is my package?"],
})
policies = pa.table({
    "id": ["p1", "p2"],
    "body": ["Refund damaged orders.", "Track delayed shipments."],
})
queries = [
    """SELECT t.id FROM tickets t
       WHERE AI.IF(PROMPT('Does the customer want a refund? {0}', t.body))""",
    """SELECT t.id, AI.CLASSIFY(t.body, ['refund', 'shipment tracking']) AS topic
       FROM tickets t""",
    """SELECT t.id, AI.EXTRACT(t.body, {'order_id': 'Copy the order ID.'}) AS fields
       FROM tickets t""",
    """SELECT t.id, AI.MAP(t.body, 'Summarize the request.', 24) AS summary
       FROM tickets t""",
    """SELECT t.id, AI.SCORE(PROMPT('Does the customer want a refund? {0}', t.body)) AS score
       FROM tickets t""",
    """SELECT t.id AS ticket, p.id AS policy FROM tickets t
       JOIN policies p ON AI.IF(PROMPT(
           'Does the policy apply to the ticket? Ticket: {0} Policy: {1}',
           t.body, p.body))""",
]
with quail.Session.connect() as session:
    session.register("tickets", tickets, id_col="id")
    session.register("policies", policies, id_col="id")
    for sql in queries:
        print(session.sql(sql).collect().to_pylist())
```

Native Splash supports all six model operations and `AI.EXTRACT_SPAN`, while DataFusion runs `AI.PARSE_DOCUMENT`, `AI.PDF_PAGES`, and `AI.IMAGE` on CPU with no model. Replace `AI.EXTRACT` with `AI.EXTRACT_SPAN` to get start and exclusive end character positions for each copied field. Qualify the document column (`t.body`) in extraction calls. Splash refuses `AI.SAE_FEATURES`, `CASE WHEN` preconditions on AI columns, `OR` predicates combining `AI.IF`, and raw image inputs inside model prompts (`splash reads no image documents`; read stored PDF text with `AI.PARSE_DOCUMENT`).

Limit the input **before** asking the model to scan a large table. An outer `LIMIT` after an AI filter can still require testing many rows to find enough matches.

```sql
WITH sample AS (SELECT id, body FROM tickets LIMIT 10)
SELECT s.id FROM sample s
WHERE AI.IF(PROMPT('Does the customer want a refund? {0}', s.body))
```

## Use another local checkpoint

1. Put a compatible checkpoint in `~/.quail/models/<name>/`. Choose an MLX quantization of `Qwen/Qwen4-35B-A3B` for your memory budget. Match the draft to the model family. `QUAIL_SPLASH_MODELS_DIR` changes the parent directory. `QUAIL_SPLASH_MODEL_DIR` selects an already prepared assembly.
2. Match a bundled spec or add `quail/specs/data/models/<name>.toml`. Copy `qwen4-35b-oq6e-mtp.toml` for another quantization of Qwen4. Set `name` to the filename stem, `hf_name` to the local path and `revision = ""`. Match the architecture, vocabulary, prompt turns and weight memory estimate to the checkpoint. The oQ6e spec uses `weight_precision = "fp8"` as a planning approximation. [Model specs](https://github.com/xdanny/quail-mlx/tree/822f746cb7642edcbfa03468a2ea3de838f612f6/quail/specs/data/models)
3. Check `hf_name` for `tokenizer.json` or `tokenizer-compat/tokenizer.json`. The planner and backend share the selected checkpoint directory. Both read the `tokenizer/` directory when you supply a prepared assembly.
4. Restart Python, use `model="<name>"` in the example and run it against the two tickets.

## Run SQL in Python

Stop Quail Server or any other Splash model before starting local SQL in another process. Use `.venv-splash/bin/python` for local SQL. The device selects Splash automatically. Change the model and device to use the same SQL on CUDA.

```python
import quail

config = quail.EngineConfig(model="qwen4-35b-oq6e-mtp", device="apple-m5-pro-64gb")
assert config.backend == "splash"
with quail.Session(config) as session:
    print(session.sql("SELECT 1").collect())
```

## Benchmark synthetic tickets

```bash
tools/bench --check
tools/bench --plan-only
tools/bench --rows 24
tools/bench splash --rows 24 --lanes 8 --kv auto
```

The check warns when `lsof` detects another process holding any registered Splash checkpoint's shards. Quail Server and the local benchmark acquire a host-wide Splash lock and refuse to load a second Splash model (such as `inkling-2-mini-native` alongside `qwen4-35b-oq6e-mtp`) while weights remain open.

`--plan-only` explains both queries without inference. The benchmark prints warmup and measurement times separately. Compare the measurement lines and check filter disagreements and cached tokens.

## Compare quail-b on Mac, CUDA and Modal

Run each command on its target host. Use the same query IDs, scale factor and reference labels. The launcher installs the benchmark dependency group for local queries. Local and Modal runs require access to the private quail-b repository. The Flight benchmark runs synthetic SQL only.

```bash
tools/bench --query IMDB-4,FEV-9 --sf 0.1 --output-dir results/mac
tools/bench cuda --model qwen4-35b-a3b-fp8 --query IMDB-4,FEV-9 --sf 0.1
tools/bench modal --model qwen4-35b-a3b-fp8 --query IMDB-4,FEV-9 --sf 0.1
```

The local runner prepares missing tables under `results/quailb_data/`. Pass `--data-dir` to read a directory containing the Parquet files directly. Pass `--ground-truth-collection` with the same collection ID on all runs to pin the reference labels.

Each run starts a fresh process per query family and runs each BIO query separately. Quail skips unsupported queries before loading weights and records the reasons in `skipped_queries`. Compare only completed queries common to both runs. The examples use the same Qwen4 family with different weight and KV precision. Differences in timing and accuracy can reflect both the model configuration and the hardware.

The Mac command saves `manifest.json`, `splash/run.json`, `splash/measurements.parquet` and the combined `measurements.parquet` under `results/mac/`. Local runs default to `results/quailb/`. CUDA and Modal use `quail/` for backend results. Modal saves runs on the `quail-results` volume.

Each completed query reports three measurements without model startup.

- Query time (`query_s` in the log, `runtime_s` in Parquet) covers raw document tables and query submission through answer preparation.
- `input_tokens_per_second` divides full prompt tokens by query time. quail-b uses the model tokenizer and counts a shared prefix once per prompt.
- `$/query` (`cost_usd`) multiplies query hours by the GPU count and the device’s hourly rate. The owned Mac profile sets the rate to zero and excludes electricity and depreciation.

## How Splash runs a query

Quail pairs local weights and draft with `install.local --draft-model` when a draft path is available. Quail sends token IDs to `splash serve-native` over a protocol 18 pipe. Splash warms scoring and one-token generation during startup.

Splash shares KV across requests in a model region. Quail assigns a fresh 128-bit `cache_salt` to each region by default. Later queries reuse the loaded model and start with isolated KV. Set `QUAIL_SPLASH_ISOLATE_QUERIES=0` to share KV across regions and clients. Keep the default for comparisons.

- **Booleans, scores and short labels.** `score_tokens` requests candidate logits for `AI.IF`, `AI.SCORE`, and `JOIN ... ON AI.IF` with `logical_max_output_tokens=0`. Splash returns `option_logits` without decoding or retrying, and `AI.SCORE` applies the same temperature-scaled sigmoid over `TRUE` and `FALSE` logits as CUDA `QuailBackend`. `AI.CLASSIFY` uses the same path if every bare and leading-space label fits in one token and there are at most 255 distinct token IDs. A single label needs no request.
- **Long labels and copied spans.** `LabelTrieMaskProvider` admits bare and spaced labels and both Qwen4 stop IDs (`248046`, `248044`). `DocumentCopyMaskProvider` admits contiguous document text. It matches normalized whitespace in UTF-8 bytes and maps back to original character offsets. Both send a `TOKEN_MASK` for each branch of the DFlash2 verification tree and force singleton continuations. Splash's constrained stop choice can yield a different span from CUDA's unrestricted top-1 stop heuristic.
- **Document reuse.** Quail sets `head_tokens = len(body)` before the question so later requests can reuse the saved Gated DeltaNet (GDN) state. Periodic checkpoints alone miss typical 400–700-token trace windows because `--cache-history-spacing` has a 4,096-token floor.
- **Concurrent requests.** The M5 Pro profile requests eight lanes. Splash can advertise fewer. Quail admits sibling fields when the first field emits a token, or when the request finishes for scoring. All requests become eligible immediately when you disable document checkpoints.

### Splash environment variables

Set variables before starting the Python process. The table shows the M5 Pro defaults for regular SQL sessions.

| Variable | Default | Values and effect |
| --- | --- | --- |
| `QUAIL_SPLASH_ROOT` | `splash` on PATH, then Homebrew | Path to the protocol-18 Splash installation. |
| `QUAIL_SPLASH_MODELS_DIR` | `~/.quail/models` | Parent directory of the source checkpoints. |
| `QUAIL_SPLASH_MODEL_DIR` | Unset | Path to a prepared Splash assembly resolving directly under `.resolved/`, with `model.json`. Skips `install.local` and draft selection. |
| `QUAIL_SPLASH_DRAFT_MODEL` | Model spec’s `splash_draft` in the matching drafts directory if present | A local draft directory adds `--draft-model`. Empty, `off`, or `none` omits the explicit flag. `install.local` still looks in the local Hugging Face cache for the family draft and fails if it finds none. |
| `QUAIL_SPLASH_MAX_CONCURRENT` | `8` | Integer, clamped to 1–8. The runtime can advertise a lower lane limit. |
| `QUAIL_SPLASH_MAX_CONTEXT` | `1048576` for `nvfp4`, `auto` for `bf16` or `int8` KV | `auto` or 1–1048576 tokens. Limits the context each request can use. |
| `QUAIL_SPLASH_MAX_MEMORY` | `40569699104` | `auto` or a positive byte count for Splash's memory budget. |
| `QUAIL_SPLASH_ISOLATE_QUERIES` | `1` | `1` isolates KV per region. `0` permits reuse across regions. |
| `QUAIL_SPLASH_MAX_CACHE_DISK` | `0` | `0` disables persistent KV. Use `auto` or a positive byte count to enable it. |
| `QUAIL_SPLASH_CACHE_DIR` | `~/.cache/quail/splash/<model>` | Directory for persistent cache files, created when persistent caching is on. |
| `QUAIL_SPLASH_KV_FORMAT` | `auto` | `nvfp4` for Qwen4-35B-A3B only. `int8` and `bf16` are also available. |
| `QUAIL_SPLASH_ACTIVATIONS` | `bf16` | `bf16` or `auto`. Keep `bf16` for Qwen4 score stability. |
| `QUAIL_SPLASH_CACHED_STATES` | Empty (Splash 1.8.0 uses `int8` by default) | Empty omits `--cached-states`. Set `int8` or `exact` to choose how Splash stores recurrent states. |
| `QUAIL_SPLASH_CACHE_HISTORY_SPACING` | `8192` | Positive integer in tokens. Values below 4096 become 4096. Passed only when persistent caching is on. |
| `QUAIL_SPLASH_HEAD_TOKENS` | `1` | `1` or `true` enables document-boundary checkpoints. `0` or `false` sends a zero head length. |

### Earlier in-process measurements

The benchmark ran six queries on the same frozen set of 24 `tau2-bench` trace windows, using Qwen4 oQ6e and DFlash2 on an M5 Pro with 64 GB. Extraction used 16 windows and asked for two fields per window. The first query started with a cold prefix cache. Times below exclude engine startup. [Published benchmark and per-query results](https://github.com/xdanny/quail-mlx/pull/2#issuecomment-7629642387)

| Backend | Lanes | Document checkpoint | KV / cached states | Six queries | Boolean retries | Dropped extracts |
| --- | ---: | --- | --- | ---: | ---: | ---: |
| Splash | 4 | Off | `nvfp4` / `int8` | 34.49 s | 0 | 0 |
| Splash | 4 | On | `nvfp4` / `int8` | 18.21 s | 0 | 0 |
| Splash | 8 | On | `nvfp4` / `int8` | 16.37 s | 0 | 0 |
| Splash | 8 | On | `bf16` / `exact` | 19.41 s | 0 | 0 |

The earlier run allowed KV reuse across queries. The current default isolates each region, so the earlier timings measure a different configuration.

### Choose Qwen4 precision

Keep `--activations bf16`. FP16 activations shifted option logits by 1–3 in tests with `auto`. Splash 1.8.0 supports `--kv-format nvfp4` only for Qwen4-35B-A3B, which trained with 4-bit KV. The separate `--cached-states int8` default quantizes saved GDN states and can flip a near-tied `AI.IF` decision after reuse. [Splash 1.8.0 KV precision](https://github.com/incoai/splash/blob/1.8.0/docs/server.md#kv-cache-precision)

Use the settings below for closer cold/warm agreement. Context defaults to `auto` with BF16 KV. BF16 KV and exact states added 3.04 s across six queries at eight lanes (19.41 s versus 16.37 s, about 19% more time).

```bash
export QUAIL_SPLASH_KV_FORMAT=bf16
export QUAIL_SPLASH_CACHED_STATES=exact
unset QUAIL_SPLASH_MAX_CONTEXT
```

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| Metal runs out of memory while loading Qwen4 | Stop the process holding the other copy. Set `QUAIL_SPLASH_MAX_MEMORY=auto` or choose a smaller byte budget. |
| Splash fails to start after switching to `bf16` KV | Unset an inherited `QUAIL_SPLASH_MAX_CONTEXT` or set it to `auto`. The default million-token limit applies only to `nvfp4`. |
| Splash writes more cache files than you want | Set `QUAIL_SPLASH_MAX_CACHE_DISK=0` before startup to turn off persistent caching. |
| Quail cannot find the Qwen tokenizer, or Splash reports `incompatible Splash Ready` | Check `hf_name`, the target directory, and `tokenizer-compat/tokenizer.json`. The target vocabulary size and configured EOS IDs must agree with the runtime. Re-fetch the matching tokenizer using the command above. |
| The same input changes label after a cache hit | Try `QUAIL_SPLASH_KV_FORMAT=bf16` and `QUAIL_SPLASH_CACHED_STATES=exact`, with `QUAIL_SPLASH_MAX_CONTEXT=auto`. Near-tied token scores can change with precision. |
| Splash says the model is not a prepared assembly or cannot find the draft | Point `QUAIL_SPLASH_MODELS_DIR` at the parent of the raw checkpoint and unset `QUAIL_SPLASH_MODEL_DIR` so Quail runs preparation. Check `QUAIL_SPLASH_DRAFT_MODEL` against the selected family. |

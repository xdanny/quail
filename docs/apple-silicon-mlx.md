# Run Quail on Apple Silicon

Quail Server runs SQL on your Mac and sends token IDs to native Splash. The Mac needs no oMLX service, CUDA, vLLM or Modal account. A client submits the same SQL over Arrow Flight whether the server runs Splash or CUDA.

**Load one Qwen4 instance at a time on a 64 GB Mac.** One instance used about 40.5 GB of Metal memory on the test M5 Pro. Stop other inference processes before the first AI query. You can start the server and explain queries without loading weights.

## Start the server and connect

After installing the runtime and checkpoint below, run the server from the checkout.

```bash
tools/bench --check
tools/serve splash --kv auto --lanes 8
```

`tools/serve` uses Splash by default. Quail loads the model on the first AI query and keeps it warm for later clients. The server listens on `127.0.0.1:50051` and saves submitted queries and results under `quail-server-data/`. Use `--listen` and `--data` to change the address and storage directory.

In another terminal, run the client from the same checkout.

```bash
tools/bench server --plan-only
tools/bench server --rows 24
```

The first command uploads synthetic tickets and asks Quail Server to explain both queries. The second runs a warmup and a measurement. Each timer covers SQL submission, queue time, execution and downloading the rows. Table upload and report retrieval fall outside the timer. The client removes its temporary tables after each pass.

The server queues SQL queries one at a time. Within a query, `--lanes` limits concurrent requests to Splash. The engine can offer fewer lanes. Check `max_num_seqs` and `kv_format` in the benchmark output for the effective settings. Set KV and lanes on the server when it starts.

Connect from Python with `.venv-server/bin/python` after the first client command.

```python
import quail

with quail.Session.connect("grpc://127.0.0.1:50051") as session:
    print(session.config)
    print(session.sql("SELECT 1").collect())
```

For another server, pass its Flight address to `Session.connect()` or `tools/bench server --endpoint`. Set `QUAIL_SERVER_TOKEN` on both sides to require a token. Keep the listener on loopback or use a secure tunnel. The server sends unencrypted traffic.

## Install Quail and choose a checkpoint

Use `uv` and Python 3.12. Native Splash 1.8.0 requires Apple Silicon and macOS 26.4 or newer. The examples use the bundled `apple-m5-pro-64gb` planning profile. Quail reads the selected device profile without probing the host. For another Mac, copy the profile under `quail/specs/data/devices/`, set the memory budget and lane count, and list `mlx_kv_formats` in preference order. Quail chooses the first format the model also lists. The M5 Pro profile chooses NVFP4 for Qwen4 oQ6e and INT8 for Inkling. Native CUDA uses BF16 KV. The oMLX server controls its own KV.

```bash
git clone https://github.com/xdanny/quail-mlx.git
cd quail-mlx
tools/bench --check
```

The launcher uses `uv.lock` to create or update `.venv-mlx` with Python 3.12. The first build needs `rustup` and Xcode Command Line Tools. The check imports the Splash protocol, validates the tokenizer and prepares the local assembly without starting inference. Missing checkpoints need a separate download. The launcher leaves your development environment and oMLX settings alone.

Keep checkpoints under `~/.quail/models/<name>` and drafts under `~/.quail/drafts/<draft>`. Pass `--models-dir /path/to/models` to use another directory. Quail looks for a sibling `drafts` directory. Quail also reuses existing files under `~/.omlx` when the default Quail folders lack the selected model. The native path never reads oMLX settings.

### Qwen4-35B-A3B

Qwen's 35B mixture-of-experts backbone activates about 3B parameters per token. It has 30 Gated DeltaNet recurrent layers and 10 Qwen Sparse Attention layers, plus a 20B n-gram embedding table and a 2B multi-token prediction (MTP) module. [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)

The local spec `qwen4-35b-oq6e-mtp` uses `Qwen4-35B-A3B-oQ6e-mtp`. Its backbone averages 6.665 bits per weight. The weights occupy 45.4 GiB on disk. [MLX model card](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ6e-mtp)

Download the weights, Qwen's compatible JSON tokenizer, and the draft. Splash uses `incoai/Qwen4-35B-A3B-DFlash2` for block-diffusion drafting and bypasses the built-in one-token MTP head. Inco AI fine-tuned the earlier `RadixArk/Qwen4-35B-A3B-Dflash2` draft on long-context data. [Draft model card](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2)

```bash
model_dir="$HOME/.quail/models/qwen4-35b-oq6e-mtp"
.venv-mlx/bin/hf download mlx-community/Qwen4-35B-A3B-oQ6e-mtp \
  --revision 4d0d781bd280aa98bddad170406e1837d10f01ce --local-dir "$model_dir"
.venv-mlx/bin/hf download Qwen/Qwen4-35B-A3B --include 'tokenizer-compat/*' \
  --revision c93e56b88723044caa5fb44d752795e41f7a0cc8 --local-dir "$model_dir"
.venv-mlx/bin/hf download incoai/Qwen4-35B-A3B-DFlash2 \
  --revision c5a9152602aa9af9165e518f1df3aa09688217fe \
  --local-dir "$HOME/.quail/drafts/qwen4-35b-dflash2"
test -s "$model_dir/tokenizer-compat/tokenizer.json"
```

### Inkling 2 Mini

`inkling-2-mini-native` occupies about 19 GiB on disk and includes a root `tokenizer.json`. Allow 32 GB or more of unified memory as a starting budget. Native Splash selects `int8` KV on the M5 Pro. You can override it with `bf16`. Splash rejects `nvfp4` outside the Qwen4-35B-A3B family. Supply `incoai/Inkling-2-Mini-DFlash2` or let Splash select a cached family draft. [Inkling weights](https://huggingface.co/thinkingmachines/Inkling-2-Mini) · [Inkling draft](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2)

```bash
.venv-mlx/bin/hf download thinkingmachines/Inkling-2-Mini \
  --local-dir "$HOME/.quail/models/inkling-2-mini-native"
.venv-mlx/bin/hf download incoai/Inkling-2-Mini-DFlash2 \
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

If Homebrew supplies another version, use the linked 1.8.0 release and set `QUAIL_SPLASH_ROOT` to the directory containing `engine/`, `python/`, `install/`, and `server/`.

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
    """SELECT t.id AS ticket, p.id AS policy FROM tickets t
       JOIN policies p ON AI.IF(PROMPT(
           'Does this policy apply to the ticket? Ticket: {0} Policy: {1}',
           t.body, p.body))""",
]
with quail.Session.connect() as session:
    session.register("tickets", tickets, id_col="id")
    session.register("policies", policies, id_col="id")
    for sql in queries:
        print(session.sql(sql).collect().to_pylist())
```

Native Splash supports all five operations and `AI.EXTRACT_SPAN`. Replace `AI.EXTRACT` with `AI.EXTRACT_SPAN` to get start and exclusive end character positions for each copied field. Qualify the document column (`t.body`) in extraction calls. Splash does not support `AI.SCORE`.

When exploring a large table, limit the input **before** asking the model. An outer `LIMIT` after an AI filter can still require testing many rows to find enough matches.

```sql
WITH sample AS (SELECT id, body FROM tickets LIMIT 10)
SELECT s.id FROM sample s
WHERE AI.IF(PROMPT('Does the customer want a refund? {0}', s.body))
```

## Use another local checkpoint

1. Put a compatible checkpoint in `~/.quail/models/<name>/`. Use an MLX quantization of `Qwen/Qwen4-35B-A3B` that fits your Mac. For direct Splash, match the draft to the model family. `QUAIL_SPLASH_MODELS_DIR` changes the parent directory. `QUAIL_SPLASH_MODEL_DIR` selects an already prepared assembly.
2. Match a bundled spec or add `quail/specs/data/models/<name>.toml`. For another quantization of Qwen4, copy `qwen4-35b-oq6e-mtp.toml`. Set `name` to the filename stem, `hf_name` to the local path and `revision = ""`. Match the architecture, vocabulary, prompt turns and weight memory estimate to the checkpoint. The oQ6e spec uses `weight_precision = "fp8"` as a planning approximation. [Model specs](https://github.com/xdanny/quail-mlx/tree/822f746cb7642edcbfa03468a2ea3de838f612f6/quail/specs/data/models)
3. Check `hf_name` for `tokenizer.json` or `tokenizer-compat/tokenizer.json`. The planner and backend share the selected checkpoint directory. With a prepared Splash assembly, both can also read its `tokenizer/` directory. For HTTP, set `QUAIL_OMLX_MODEL` if the server advertises a different ID.
4. Restart Python, use `model="<name>"` in the example and run it against the two tickets.

## Benchmark in one process

Stop Quail Server before opening the same checkpoint in a separate process. The launcher selects the MLX environment without vLLM, Torch, Modal or quail-b for synthetic tickets.

```bash
tools/bench --check
tools/bench --plan-only
tools/bench --rows 24
tools/bench splash --rows 24 --lanes 8 --kv auto
tools/bench omlx --rows 24 --lanes 8
```

On macOS, when `lsof` can see another process holding the selected checkpoint shards, the native check prints a warning and both Quail Server and the local benchmark refuse to load a second copy. Check other models and available memory separately.

For in-process runs, `--plan-only` checks both queries offline. Each run prints warmup and measurement times separately. The filter and summary share ticket text within each pass. Compare the measurement lines and check filter disagreements and cached tokens. In-process Splash benchmarks default to `QUAIL_SPLASH_MAX_CACHE_DISK=0` to avoid reuse across runs.

For quail-b, use `tools/bench splash --query IMDB-4 --sf 0.1`. The quail-b runner uses a local session to collect operator answers for scoring. The Flight benchmark runs synthetic SQL. The launcher adds the benchmark dependency group, which requires access to the private quail-b repository. Supply `--data-dir` to use local Parquet files. The runner saves results under `results/quailb/` unless you pass `--output-dir`.

## How Splash runs a query

Quail pairs local weights and draft with `install.local --draft-model` when a draft path is available. It sends token IDs to `splash serve-native` over a binary wire v18 pipe, bypassing HTTP and the oMLX adapter.

- **Booleans and short labels.** For `AI.IF` and `JOIN ... ON AI.IF`, `score_tokens` requests candidate logits with `logical_max_output_tokens=0`. Splash returns `option_logits` without decoding or retrying. `AI.CLASSIFY` uses the same path if every bare and leading-space label fits in one token and there are at most 255 distinct token IDs. A single label needs no request.
- **Long labels and copied spans.** `LabelTrieMaskProvider` admits bare and spaced labels and both Qwen4 stop IDs (`248046`, `248044`). `DocumentCopyMaskProvider` admits contiguous document text. It matches normalized whitespace in UTF-8 bytes and maps back to original character offsets. Both send a `TOKEN_MASK` for each branch of the DFlash2 verification tree and force singleton continuations. Splash's constrained stop choice can yield a different span from CUDA's unrestricted top-1 stop heuristic.
- **Document reuse.** Quail sets `head_tokens = len(body)` before the question so later requests can reuse the saved Gated DeltaNet (GDN) state. Periodic checkpoints alone miss typical 400–700-token trace windows because `--cache-history-spacing` has a 4,096-token floor.
- **Concurrent requests.** The M5 Pro profile requests eight lanes. Splash can advertise fewer. Quail admits sibling fields when the first field emits a token, or when the request finishes for scoring. With document checkpoints disabled, all requests are eligible immediately.

### Splash environment variables

Set variables before starting the Python process. The table shows the M5 Pro defaults for regular SQL sessions.

| Variable | Default | Values and effect |
| --- | --- | --- |
| `QUAIL_SPLASH_ROOT` | `splash` on PATH, then Homebrew | Path to the protocol-18 Splash installation. |
| `QUAIL_MLX_MODELS_DIR` | `~/.quail/models` for native Splash | Parent directory of the source checkpoints for both modes. |
| `QUAIL_SPLASH_MODELS_DIR` | Unset | Override the shared directory for native Splash only. |
| `QUAIL_SPLASH_MODEL_DIR` | Unset | Path to a prepared Splash assembly resolving directly under `.resolved/`, with `model.json`. Skips `install.local` and draft selection. |
| `QUAIL_SPLASH_DRAFT_MODEL` | Model spec’s `mlx_draft` in the matching drafts directory if present | A local draft directory adds `--draft-model`. Empty, `off`, or `none` omits the explicit flag. `install.local` still looks in the local Hugging Face cache for the family draft and fails if it finds none. |
| `QUAIL_SPLASH_MAX_CONCURRENT` | `8` | Integer, clamped to 1–8. The runtime can advertise a lower lane limit. |
| `QUAIL_SPLASH_MAX_CONTEXT` | `1048576` for `nvfp4`, `auto` for `bf16` or `int8` KV | `auto` or 1–1048576 tokens. Limits the context each request can use. |
| `QUAIL_SPLASH_MAX_MEMORY` | `40569699104` | `auto` or a positive byte count for Splash's memory budget. |
| `QUAIL_SPLASH_MAX_CACHE_DISK` | `17179869184` (16 GiB) | `auto` or a nonnegative byte count. `0` turns the persistent cache off. |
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
| oMLX HTTP | 4 | Server-managed | Server-managed | 39.15 s | 18 | 1 |
| Splash | 4 | Off | `nvfp4` / `int8` | 34.49 s | 0 | 0 |
| Splash | 4 | On | `nvfp4` / `int8` | 18.21 s | 0 | 0 |
| Splash | 8 | On | `nvfp4` / `int8` | 16.37 s | 0 | 0 |
| Splash | 8 | On | `bf16` / `exact` | 19.41 s | 0 | 0 |

With document checkpoints, four lanes ran the six queries 2.15× faster than HTTP and eight lanes ran them 2.39× faster. Cold boot took 11.9 s with four lanes and 29.1 s with eight. Warm HTTP queries for policy, tools, classification and extraction reused 7–32% of prompt tokens. Splash reached 86–90% on those queries and 96% on the combined gate and map with `nvfp4`.

### Choose Qwen4 precision

Keep `--activations bf16`. With `auto`, FP16 activations shifted option logits by 1–3 in the tests. Splash 1.8.0 supports `--kv-format nvfp4` only for Qwen4-35B-A3B, which trained with 4-bit KV. The separate `--cached-states int8` default quantizes saved GDN states and can flip a near-tied `AI.IF` decision after reuse. [Splash 1.8.0 KV precision](https://github.com/incoai/splash/blob/1.8.0/docs/server.md#kv-cache-precision)

For closer cold/warm agreement, use the settings below. Context defaults to `auto` with BF16 KV. At eight lanes, BF16 KV and exact states added 3.04 s across six queries (19.41 s versus 16.37 s, about 19% more time).

```bash
export QUAIL_SPLASH_KV_FORMAT=bf16
export QUAIL_SPLASH_CACHED_STATES=exact
unset QUAIL_SPLASH_MAX_CONTEXT
```

## Optional compatibility with a running oMLX server

Skip the HTTP adapter when using native Splash. If another application already runs oMLX, the existing `omlx` backend can share its model. Quail checks the advertised model ID before sending prompts. [oMLX installation](https://github.com/jundot/omlx#install)

```bash
tools/bench omlx --check
tools/bench omlx --base-url http://127.0.0.1:8000
```

The HTTP backend checks `/v1/models` at engine startup and sends each prompt to `/v1/completions`.

```python
import quail

config = quail.EngineConfig(
    backend="omlx", model="qwen4-35b-oq6e-mtp", device="apple-m5-pro-64gb"
)
```

| Variable | Default and behavior |
| --- | --- |
| `QUAIL_OMLX_BASE_URL` | Uses `server.host` and `server.port` from the oMLX data directory’s `settings.json`, defaulting to `http://127.0.0.1:8000`. Wildcard bind addresses resolve to loopback. A trailing `/v1` is accepted. |
| `QUAIL_OMLX_API_KEY` | Optional bearer token. When unset, Quail uses `auth.api_key` from the same settings file only if the URL matches the configured scheme, host and port. |
| `QUAIL_OMLX_MODEL` | Overrides the model ID sent to the server. An empty or unset value uses the Quail spec name. The server model must use the tokenizer and prompt format in the spec. |
| `QUAIL_OMLX_MAX_CONCURRENCY` | Defaults to the device profile’s concurrency (8 on the M5 Pro, fallback 4). Controls HTTP workers. The server sets its own decoding limit. |

Quail sets the HTTP timeout to 120 seconds with a 5-second connect timeout. Both are fixed in the [oMLX backend](https://github.com/xdanny/quail-mlx/blob/822f746cb7642edcbfa03468a2ea3de838f612f6/quail/baselines/omlx.py).

Quail requests one boolean token and sets `logit_bias` for the allowed token IDs. The oMLX Splash adapter can drop the bias. On an invalid answer, Quail retries once if the prompt has the expected turn suffix. It asks for one word with an eight-token budget. A standalone `TRUE` or `FALSE` may include wrapping such as `Answer: **TRUE**`. A sentence containing either word fails validation. Direct Splash scores the tokens without generating a reply.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| Metal runs out of memory while loading Qwen4 | Stop the process holding the other copy. Set `QUAIL_SPLASH_MAX_MEMORY=auto` or choose a byte budget that fits your Mac. |
| Splash fails to start after switching to `bf16` KV | Unset an inherited `QUAIL_SPLASH_MAX_CONTEXT` or set it to `auto`. The default million-token limit applies only to `nvfp4`. |
| Splash writes more cache files than you want | Set `QUAIL_SPLASH_MAX_CACHE_DISK=0` before startup to turn off persistent caching. |
| Quail cannot find the Qwen tokenizer, or Splash reports `incompatible Splash Ready` | Check `hf_name`, the target directory, and `tokenizer-compat/tokenizer.json`. The target vocabulary size and configured EOS IDs must agree with the runtime. Re-fetch the matching tokenizer using the command above. |
| The same input changes label after a cache hit | Try `QUAIL_SPLASH_KV_FORMAT=bf16` and `QUAIL_SPLASH_CACHED_STATES=exact`, with `QUAIL_SPLASH_MAX_CONTEXT=auto`. Near-tied token scores can change with precision. |
| Splash says the model is not a prepared assembly or cannot find the draft | Point `QUAIL_SPLASH_MODELS_DIR` at the parent of the raw checkpoint and unset `QUAIL_SPLASH_MODEL_DIR` so Quail runs preparation. Check `QUAIL_SPLASH_DRAFT_MODEL` against the selected family. |

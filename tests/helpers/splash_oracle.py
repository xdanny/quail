"""Answer Splash protocol 18 requests from the test oracle without loading weights."""

import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gigatoken import Tokenizer  # noqa: E402

from helpers.oracle import Oracle  # noqa: E402
from helpers.sessions import TOKENIZER  # noqa: E402
from quail.baselines import splash  # noqa: E402
from quail.specs import MODELS  # noqa: E402


def main():
    wire, _ = splash.native_modules(splash.splash_root())
    tokenizer = Tokenizer(TOKENIZER)
    oracle = Oracle(filters=lambda alias, row, position: row % 2 == 0,
                    maps=lambda spec, row: "summary")

    def send(kind, payload):
        sys.stdout.buffer.write(wire.serialize_frame(wire.Frame(kind, payload)))
        sys.stdout.buffer.flush()

    assert sys.argv[1] == "serve-native"
    vocab = MODELS["qwen4-35b-oq6e-mtp"].vocab
    stop = 3099
    send(wire.FrameType.READY, wire._READY.pack(2, 4096, 0, vocab, 5, 1)
         + struct.pack("<I", stop))
    while header := sys.stdin.buffer.read(wire.FRAME_HEADER_BYTES):
        _, _, kind, size = wire._HEADER.unpack(header)
        data = sys.stdin.buffer.read(size)
        if kind != wire.FrameType.REQUEST:
            continue
        fields = wire._REQUEST.unpack_from(data)
        request, length = fields[0], fields[6]
        offset = wire._REQUEST.size
        prompt = struct.unpack_from(f"<{length}I", data, offset)
        text = tokenizer.decode(prompt).decode()
        row = 0 if "review 0 " in text or "order broke" in text else 1
        send(wire.FrameType.START, wire._START.pack(request, 0, 0, 0, 0, 0, 0, 0))
        logits, tokens = [], []
        if fields[5] == 0:
            answer = "TRUE" if oracle.filters("r", row, 0) else "FALSE"
            selected = int(tokenizer.encode(answer)[0])
            options = struct.iter_unpack("<I", data[offset + 4 * length:])
            logits = [float(token == selected) for token, in options]
        else:
            tokens = [*tokenizer.encode(oracle.maps(None, row)), stop]
            send(wire.FrameType.TOKENS, wire._TOKENS.pack(request, 0, len(tokens))
                 + struct.pack(f"<{len(tokens)}I", *tokens))
        send(wire.FrameType.DONE, wire._DONE.pack(
            request, wire.FinishReason.STOP, 0, length, len(tokens),
            1, int(bool(tokens)), 2, 0, 0, 0, 0, len(logits))
            + struct.pack(f"<{len(logits)}f", *logits))


if __name__ == "__main__":
    main()

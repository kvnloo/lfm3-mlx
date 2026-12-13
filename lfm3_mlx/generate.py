"""Continuous generation with independent prompt, RNG, and stop state per request."""
from dataclasses import dataclass
import math
import random


@dataclass(frozen=True)
class Request:
    prompt: tuple[int, ...]
    max_new_tokens: int
    seed: int = 0
    eos: tuple[int, ...] = ()
    stops: tuple[str, ...] = ()


def _schedule(requests, width, tick, decode):
    queue = iter(enumerate(requests))
    slots = [None] * width
    positions = [0] * width
    while True:
        tokens, draws = [0] * width, [0.] * width
        for lane, slot in enumerate(slots):
            if slot is None:
                positions[lane] = 0
                pair = next(queue, None)
                if pair is None:
                    continue
                i, req = pair
                slot = slots[lane] = (i, req, [], random.Random(req.seed))
            else:
                positions[lane] += 1
            i, req, output, rng = slot
            pos = positions[lane]
            tokens[lane] = req.prompt[pos] if pos < len(req.prompt) else output[-1]
            if pos >= len(req.prompt) - 1:
                draws[lane] = rng.random()
        if not any(slots):
            return

        result = tick(tokens, positions, draws)
        for lane, slot in enumerate(slots):
            if slot is None:
                continue
            i, req, output, _ = slot
            if positions[lane] < len(req.prompt) - 1:
                continue
            token = result[lane]
            output.append(token)
            if token in req.eos or (req.stops and any(s in decode(output) for s in req.stops)):
                reason = 'stop'
            elif len(output) == req.max_new_tokens:
                reason = 'length'
            else:
                continue
            slots[lane] = None
            yield i, output, reason


def generate(model, requests, *, width, bits=None, temp=0., top_p=1., decode=None,
             layers_per_quantum=None, sync=None, kv_bits_by_layer=None):
    """Yield (input index, generated IDs including stop, reason) in completion order."""
    requests = list(requests)
    if width < 1 or not math.isfinite(temp) or temp < 0 or not 0 < top_p <= 1:
        raise ValueError('invalid sampling parameters')
    for req in requests:
        if not req.prompt or req.max_new_tokens < 1 or len(req.prompt) + req.max_new_tokens - 1 > model.maxT:
            raise ValueError('empty request or context exceeded')
        if any(not 0 <= t < model.c.vocab for t in req.prompt):
            raise ValueError('invalid token')
        if req.stops and (decode is None or not all(req.stops)):
            raise ValueError('stop strings require a decoder and nonempty strings')
    if not requests:
        return
    from .model import RaggedDecoder, mx
    width = min(width, len(requests))
    d = RaggedDecoder(model, width, bits, layers_per_quantum=layers_per_quantum, sync=sync,
                      kv_bits_by_layer=kv_bits_by_layer)

    def tick(tokens, positions, draws):
        logits = d.logits(tokens, positions)
        if temp == 0:
            out = mx.argmax(logits, axis=-1)
        else:
            scaled = logits.astype(mx.float32) / temp
            order = mx.argsort(-scaled, axis=-1)
            probs = mx.softmax(mx.take_along_axis(scaled, order, axis=-1), axis=-1)
            cdf = mx.cumsum(probs, axis=-1)
            cutoff = mx.minimum(mx.sum(cdf < top_p, axis=-1, keepdims=True), logits.shape[-1] - 1)
            mass = mx.take_along_axis(cdf, cutoff, axis=-1)
            index = mx.minimum(mx.sum(cdf <= mass * mx.array(draws)[:, None], axis=-1, keepdims=True), cutoff)
            out = mx.take_along_axis(order, index, axis=-1)[:, 0]
        if sync:
            sync(out)
        return out.tolist()

    yield from _schedule(requests, width, tick, decode)

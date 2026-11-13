"""train a tiny gpt on a text file and print a sample"""

import argparse

import numpy as np

from gpt import GPT, Vocab, hold_out, perplexity, softmax, train


def main(argv=None):
    p = argparse.ArgumentParser(description="train a tiny gpt on a text file and print a sample")
    p.add_argument("file")
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--block", type=int, default=32)
    p.add_argument("--embd", type=int, default=32)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--chars", type=int, default=160)
    p.add_argument("--temp", type=float, default=0.8)
    p.add_argument("--topk", type=int, default=8, help="only sample from this many likely characters. 0 keeps the full vocab")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--prompt", default="")
    p.add_argument("--next", help="print the likely next characters after this text")
    args = p.parse_args(argv)

    with open(args.file, encoding="utf-8") as f:
        text = f.read()
    if text == "":
        raise SystemExit("file is empty")

    v = Vocab()
    nchars = v.fit(text)
    ids = np.array(v.encode(text), dtype=np.int64)
    if args.block < 1:
        raise SystemExit("block has to be an int >= 1")
    if len(ids) < args.block + 1:
        raise SystemExit("file is shorter than the block")

    prompt = args.prompt if args.prompt else text[: min(12, len(text))]
    try:
        if args.next is not None:
            if args.next == "":
                raise SystemExit("next text is empty")
            v.encode(args.next)
        v.encode(prompt)
    except ValueError as e:
        raise SystemExit(str(e))

    if args.topk < 0:
        raise SystemExit("topk has to be >= 0")
    topk = None if args.topk == 0 else args.topk

    seed = args.seed
    m = GPT(
        nchars,
        n_embd=args.embd,
        n_head=args.heads,
        n_layer=args.layers,
        block=args.block,
        seed=0 if seed is None else seed,
    )
    train_ids, held = hold_out(ids, args.block)
    losses = train(
        m, train_ids, steps=args.steps, lr=args.lr, batch=args.batch,
        seed=0 if seed is None else seed, clip=1.0,
    )
    print("trained on %d chars vocab %d" % (len(train_ids), nchars))
    if held is not None:
        print("held out %d chars" % len(held))
    print("loss %.3f -> %.3f" % (losses[0], losses[-1]))
    print("perplexity %.2f" % perplexity(m, train_ids))
    if held is not None:
        print("held-out %.2f" % perplexity(m, held))

    if args.next is not None:
        ctx = np.array(v.encode(args.next), dtype=np.int64)
        logits = m.forward(ctx[None, -m.block:])[0, -1]
        probs = softmax(logits)
        top = np.argsort(probs)[-5:][::-1]
        print("next:")
        for i in top:
            print("  %-6s %.3f" % (repr(v.itos[int(i)]), float(probs[i])))

    start = np.array(v.encode(prompt), dtype=np.int64)
    if start.size == 0:
        start = ids[:1]
    out = m.generate(start, args.chars, temp=args.temp, seed=seed, topk=topk)
    print(v.decode(out))


if __name__ == "__main__":
    main()

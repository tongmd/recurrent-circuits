"""Stage-2 trainer: group prefix-product / streaming tasks, curriculum, scales.

Scales: s = 2-layer d=128 h4 (pilot-matched), m = 2-layer d=256 h8,
        l = 4-layer d=512 h8.
T schedules: log  -> T = ceil(log2 n) + 3 (jitter ±1 in training)
             fixed-> T = 12
             nplus-> T = n + 2 (streaming)
Curriculum (Merrill&Sabharwal warn direct long-length training fails):
stages of max length with promotion on in-dist accuracy.
"""

import argparse, json, math, os, time
import torch
import torch.nn.functional as F

from groups import gen_group, vocab_size as gvocab
from tasks import gen_parity, VOCAB_SIZE as PVOCAB
from model import LoopedTransformer

SCALES = {"s": dict(d=128, heads=4, layers=2),
          "m": dict(d=256, heads=8, layers=2),
          "l": dict(d=512, heads=8, layers=4)}


def make_gen(task):
    if task == "parity":
        return lambda b, n, device, g: gen_parity(b, n, device=device, generator=g), PVOCAB
    return (lambda b, n, device, g: gen_group(task, b, n, device=device, generator=g),
            gvocab(task))


def loops_for(tsched, n, jitter=0):
    if tsched == "log":
        return max(int(math.ceil(math.log2(max(n, 2)))) + 3 + jitter, 2)
    if tsched == "fixed":
        return 12
    if tsched == "nplus":
        return n + 2
    raise ValueError(tsched)


@torch.no_grad()
def evaluate(model, gen, n, T, device, stream, batch=256, iters=4):
    accs = []
    for _ in range(iters):
        inp, tgt = gen(batch, n, device, None)
        logits = model(inp, T, stream=stream)
        m = tgt != -100
        ok = ((logits.argmax(-1) == tgt) | ~m).all(dim=1)
        accs.append(ok.float().mean().item())
    return sum(accs) / len(accs)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=["s5", "s4", "z60", "parity"], required=True)
    p.add_argument("--scale", choices=list(SCALES), default="s")
    p.add_argument("--tsched", choices=["log", "fixed", "nplus"], default="log")
    p.add_argument("--stream", type=int, default=0)
    p.add_argument("--inject", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--stages", default="8:6000,16:8000,32:10000",
                   help="maxlen:maxsteps per curriculum stage")
    p.add_argument("--batch", type=int, default=0, help="0 = auto by scale")
    p.add_argument("--lr", type=float, default=0.0, help="0 = auto by scale")
    p.add_argument("--promote-acc", type=float, default=0.98)
    p.add_argument("--outdir", required=True)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda"
    os.makedirs(args.outdir, exist_ok=True)
    sc = SCALES[args.scale]
    batch = args.batch or (128 if args.scale == "l" else 256)
    lr = args.lr or (2e-4 if args.scale == "l" else 3e-4)
    if args.stream:
        args.tsched = "nplus"

    gen, vocab = make_gen(args.task)
    model = LoopedTransformer(vocab, d=sc["d"], heads=sc["heads"],
                              layers=sc["layers"], pos="nope",
                              inject=bool(args.inject) or bool(args.stream)).to(device)
    nparam = sum(x.numel() for x in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    stages = [(int(a), int(b)) for a, b in
              (s.split(":") for s in args.stages.split(","))]
    log, t0, gstep = [], time.time(), 0
    for si, (nmax, max_steps) in enumerate(stages):
        nmin = 2 if si == 0 else stages[si - 1][0] // 2
        for step in range(max_steps):
            n = int(torch.randint(nmin, nmax + 1, (1,)))
            jit = int(torch.randint(-1, 2, (1,))) if args.tsched == "log" else 0
            T = loops_for(args.tsched, n, jit)
            inp, tgt = gen(batch, n, device, None)
            logits = model(inp, T, stream=bool(args.stream))
            loss = F.cross_entropy(logits.view(-1, vocab), tgt.view(-1),
                                   ignore_index=-100)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            gstep += 1
            if step % 500 == 0 or step == max_steps - 1:
                acc = evaluate(model, gen, nmax, loops_for(args.tsched, nmax),
                               device, bool(args.stream), iters=2)
                log.append({"stage": si, "nmax": nmax, "step": gstep,
                            "loss": round(loss.item(), 5), "acc": round(acc, 4),
                            "sec": round(time.time() - t0)})
                print(json.dumps(log[-1]), flush=True)
                if acc >= args.promote_acc and step >= 500:
                    break

    evals = {}
    eval_ns = [16, 32, 64, 128] if args.stream else [16, 32, 64, 128, 256]
    for n in eval_ns:
        T = loops_for(args.tsched, n)
        evals[f"n{n}_T{T}"] = evaluate(model, gen, n, T, device, bool(args.stream))
        if args.tsched == "log" and n > 32:   # rescue-surface extra points
            for Tx in (T + 3, max(T - 2, 2)):
                evals[f"n{n}_T{Tx}"] = evaluate(model, gen, n, Tx, device, False)
    result = {"args": vars(args), "nparam": nparam, "log": log, "evals": evals}
    with open(os.path.join(args.outdir, "result.json"), "w") as f:
        json.dump(result, f, indent=1)
    torch.save(model.state_dict(), os.path.join(args.outdir, "model.pt"))
    print("EVALS", json.dumps(evals), flush=True)


if __name__ == "__main__":
    main()

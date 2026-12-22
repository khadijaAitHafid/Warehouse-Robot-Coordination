"""Capture simulation states without changing actions or RNG state."""
import json
from pathlib import Path

def snapshot(env):
    return [list(env.positions), list(env.goals), list(env.dynamic_obstacles),
            env.delivered_orders, env.conflict_count,
            [o is not None and o["status"] == "to_delivery" for o in env.orders]]

def record(data, method, env, seed, frames, train_seed=None, greedy=False):
    label = {"ctde":"CTDE avec attention", "independent":"A2C indépendant", "cbs":"CBS"}[method]
    if method != "cbs":
        label += f" · entraînement {train_seed} · " + ("argmax" if greedy else "échantillonnage")
    data[f"{label} · {env.n} robots · épisode {seed}"] = [list(env.static_obstacles), frames]

def save(data, path):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8-sig")
    path.write_text(template.replace("DATASET", json.dumps(data,default=int)),encoding="utf8")
    print("3D:", path.resolve())

def after_training(checkpoint, args):
    from argparse import Namespace
    from evaluate import evaluate
    options = Namespace(**vars(args))
    options.episodes, options.seed = 1, args.preview_seed
    options.cbs_budget, options.cbs_nodes, options.greedy = .05, 100, False
    data = {}
    evaluate(args.method, args.robots, options, checkpoint, data)
    save(data, checkpoint.with_suffix(".html"))

"""Compare full and rank-two adapter training on the same seeded affine task."""

import argparse
from pathlib import Path
import statistics
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]

WORKLOAD = """
import ad
import compute as c
import nn
import random as r
import tensor as t

let generator = r.generator(2603)
def sample(rows, columns, scale):
    return t.reshape(r.uniform(generator,-scale,scale,rows*columns),[rows,columns])
let base = sample(36,40,0.2)
let target_down = sample(36,2,0.3)
let target_up = sample(2,40,0.4)
let train_x = sample(48,36,1)
let test_x = sample(24,36,1)
def target(x):
    return nn.linear(x,base)+nn.linear(nn.linear(x,target_down),target_up)
let train_y = target(train_x)
let test_y = target(test_x)
let params = PARAMETERS
let state = nil
def predict(x, p):
    return PREDICTION
let initial = nn.rmse(predict(test_x,params),test_y)
t.save("before.atn",base)
let start = monotonic()
for step in range(300):
    let tracked = nn.parameters(params)
    let loss = nn.mse(predict(train_x,tracked),train_y)
    nn.backward(loss,tracked)
    let next = nn.adam(params,nn.gradients(tracked),state,{"lr":0.02})
    params = next["parameters"]
    state = next["state"]
let seconds = monotonic()-start
let peak = c.memory_stats()["peak_budgeted_bytes"]
let final = nn.rmse(predict(test_x,params),test_y)
if final > 0.001:
    raise {"code":"verification","message":"training did not reach held-out RMSE threshold"}
t.save("after.atn",base)
print(initial,final,seconds,peak)
"""


def run(binary, adapter):
    parameters = "nn.lora_init(36,40,2,2604)" if adapter else "[base]"
    prediction = "nn.lora_linear(x,base,p[0],p[1],2)" if adapter else "nn.linear(x,p[0])"
    source = WORKLOAD.replace("PARAMETERS", parameters).replace("PREDICTION", prediction)
    with tempfile.TemporaryDirectory(prefix="arda-lora-") as temporary:
        directory = Path(temporary)
        script = directory / "train.arda"
        script.write_text(source, encoding="utf-8")
        result = subprocess.run([binary, script], cwd=directory, capture_output=True,
                                text=True, timeout=120)
        if result.returncode:
            raise RuntimeError(result.stderr)
        if adapter and (directory / "before.atn").read_bytes() != (directory / "after.atn").read_bytes():
            raise RuntimeError("frozen base changed")
        return tuple(map(float, result.stdout.split()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arda", type=Path, default=ROOT / "arda")
    parser.add_argument("--runs", type=int, default=5)
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")
    binary = args.arda.resolve()
    results = {False: [], True: []}
    for repeat in range(args.runs):
        for adapter in (bool(repeat % 2), not bool(repeat % 2)):
            results[adapter].append(run(binary, adapter))
    for adapter, rows in results.items():
        count = 2 * (36 + 40) if adapter else 36 * 40
        initial, final, seconds, peak = map(statistics.median, zip(*rows))
        print(f"{'lora' if adapter else 'full'} trainable={count} adam_moments_bytes={16*count} "
              f"initial_rmse={initial:.9g} heldout_rmse={final:.9g} "
              f"median_seconds={seconds:.6f} median_peak_budgeted_bytes={peak:.0f}")


if __name__ == "__main__":
    main()

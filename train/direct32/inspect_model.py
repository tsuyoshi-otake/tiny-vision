"""Check spatial filter independence and optionally ablate each added layer."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

import direct
import network


def decode(model):
    script = """
    const {unpack,decode}=require('./codec.cjs')
    const {body}=unpack(require('node:fs').readFileSync(0))
    process.stdout.write(JSON.stringify(decode(body),
      (_,x)=>x instanceof Float32Array ? Array.from(x) : x))
    """
    data = json.loads(subprocess.check_output(
        ['node', '-e', script], cwd=Path(__file__).resolve().parent, input=model))
    layers = []
    for shape, layer in zip(direct.SHAPES, data['layers'], strict=True):
        w = np.array(layer['weights'], 'f').reshape(*shape[:-1], 2*shape[-1])
        layers.append((w, np.array(layer['bias'], 'f')))
    return layers, np.array(data['head'], 'f').reshape(5, 8).T, np.array(data['bias'], 'f')


def projection(base, added):
    """Compare flattened kernels, excluding bias. Each output is one column."""
    a = base.reshape(-1, base.shape[-1]).astype('d')
    b = added.reshape(-1, added.shape[-1]).astype('d')
    rank = int(np.linalg.matrix_rank(a))
    basis = np.linalg.svd(a, full_matrices=False)[0][:, :rank]
    residual = np.linalg.norm(b - basis @ (basis.T @ b), axis=0)
    norm = np.linalg.norm(b, axis=0)
    ratios = np.divide(residual, norm, out=np.zeros_like(norm), where=norm > 0)
    return dict(base_rank=rank, added_rank=int(np.linalg.matrix_rank(b)),
                augmented_rank=int(np.linalg.matrix_rank(np.column_stack((a, b)))),
                residual_ratio_min=float(ratios.min()), residual_ratio_mean=float(ratios.mean()))


def inspect_layers(net):
    frozen, _, _ = network.bases()[2]
    stages = []
    for i, ((k, _, _), (added, _)) in enumerate(zip(frozen, net[0], strict=True)):
        # The first descriptor has one alignment channel. Later frozen filters
        # have zero weights for all four added inputs at every spatial offset.
        channels = 16 if i else 15
        old = k[:, :, :channels]
        full = np.pad(old, ((0, 0), (0, 0), (0, added.shape[2]-channels), (0, 0)))
        stages.append(dict(stage=i+1, added_filters=added.shape[-1],
                           full=projection(full, added),
                           old_inputs_only=projection(old, added[:, :, :channels])))
    return stages


def ablate(net, fit):
    arrays = [np.load(fit/f'{i}.npy', mmap_mode='r') for i in range(6)]
    n = len(arrays[0])
    ids = np.linspace(0, n-1, min(512, n), dtype=int)
    xs = [x[ids] for x in arrays]
    layers, head, bias = net

    def predict(weights):
        out, tape = direct.forward(xs, (weights, head, bias))
        return out, tape[-1][2].reshape(len(ids), 8)

    def rms(x):
        return float(np.sqrt(np.mean(np.square(x, dtype='d'))))

    out, features = predict(layers)
    tests = []
    for i, (kernel, offset) in enumerate(layers):
        disabled = layers.copy()
        disabled[i] = (np.zeros_like(kernel), np.zeros_like(offset))
        ablated, last = predict(disabled)
        delta = out - ablated
        tests.append(dict(zeroed_stage=i+1, changed_rows=int(np.any(delta != 0, axis=1).sum()),
                          final_features_delta_rms=rms(features-last),
                          score_delta_rms=rms(delta[:, 0]), box_delta_rms=rms(delta[:, 1:])))
    return dict(evenly_spaced_fit_rows=len(ids), total_fit_rows=n, ablations=tests)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path, nargs='?', default=Path(__file__).with_name('vision-direct.bin'))
    parser.add_argument('--fit', type=Path, help='Directory of frozen B features from prepare.py')
    args = parser.parse_args()
    model = args.model.read_bytes()
    net = decode(model)
    report = dict(model_bytes=len(model), sha256=hashlib.sha256(model).hexdigest(),
                  stages=inspect_layers(net))
    if args.fit:
        report['fit'] = ablate(net, args.fit)
    print(json.dumps(report, indent=2, allow_nan=False))

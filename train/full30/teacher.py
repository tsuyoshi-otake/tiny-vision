"""Cache only the frozen first spatial basis (before any learned transform) and teacher."""
import hashlib
import sys
from pathlib import Path
import numpy as np
from network import bases, conv, forward


def prepare(file, folder):
    models = bases()
    with file.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    assert digest == "a1c5efbebc62bf9fb709030892584499d08628ee65e7a3069bfd6407d3a4482a"
    rows = np.memmap(file, '<f4', 'r', shape=(68633, 2168))
    folder.mkdir()
    np.save(folder/'labels.npy', rows[:, :8])
    z = np.lib.format.open_memmap(folder/'z.npy', 'w+', '<f4', shape=(len(rows), 13, 7, 16))
    truth = np.empty((3, len(rows), 5), 'f')
    for i in range(0, len(rows), 256):
        a = slice(i, i+256)
        z[a] = conv(rows[a, 8:].reshape(-1, 15, 9, 16), models[0][0][0])
        for j, model in enumerate(models):
            truth[j, a] = forward(z[a], model)[0]
    assert np.isfinite(truth).all()
    np.save(folder/'teacher.npy', truth)
    for j in range(3):
        for name, mask in [('positive', rows[:,0]>0), ('hard', rows[:,7]>0)]:
            print(j,name,np.percentile(truth[j,mask,0], [5,25,50,75,95]))


if __name__ == '__main__':
    prepare(*map(Path,sys.argv[1:]))

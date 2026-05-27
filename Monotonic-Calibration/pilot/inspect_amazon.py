import sys
import numpy as np
from scipy.io import loadmat

FILE_PATH = r"c:\Users\Kshit\Desktop\pilot\Amazon.mat"

try:
    data = loadmat(FILE_PATH, struct_as_record=False, squeeze_me=True)
    print("Loader: scipy.io.loadmat")
    print("Format: standard MATLAB (not v7.3 HDF5)")
    keys = [k for k in data.keys() if not k.startswith('__')]
except NotImplementedError:
    import h5py
    data = h5py.File(FILE_PATH, 'r')
    print("Loader: h5py.File")
    print("Format: MATLAB v7.3 (HDF5)")
    keys = list(data.keys())

print(f"\nTop-level keys ({len(keys)} found):")
for k in keys:
    print(f"  - {k}")

print("\nField inspection")
for k in keys:
    obj = data[k]
    print(f"\nKey: '{k}'")
    print(f"   Type: {type(obj).__name__}")

    if hasattr(obj, 'shape'):
        print(f"   Shape: {obj.shape}")
    if hasattr(obj, 'dtype'):
        print(f"   Dtype: {obj.dtype}")

    try:
        if isinstance(obj, np.ndarray):
            arr = obj
        elif hasattr(obj, 'value'):
            arr = obj.value
        elif hasattr(obj, '__getitem__') and not isinstance(obj, (str, bytes)):
            arr = np.array(obj)
        else:
            arr = np.array(obj)

        if arr.dtype == object:
            print(f"   Object array: {arr.ravel()[:3]}")
        else:
            print(f"   Sample values: {arr.ravel()[:5]}")
            if np.issubdtype(arr.dtype, np.number):
                print(f"   Min/Max: {arr.min():.6g} / {arr.max():.6g}")
                if arr.ndim == 2 and arr.shape[0] == arr.shape[1]:
                    nnz = np.count_nonzero(arr)
                    print(f"   Non-zeros: {nnz} ({nnz / arr.size * 100:.2f}% dense)")
    except Exception as e:
        print(f"   Could not sample: {e}")

print("\nSemantic guess")
candidates = {
    'adjacency': [],
    'features': [],
    'labels': [],
    'masks': [],
    'edges': [],
    'other': []
}

for k in keys:
    try:
        arr = np.array(data[k])
        shape = arr.shape
        dtype = arr.dtype
        name = k.lower()

        if 'adj' in name or 'net' in name or 'graph' in name:
            candidates['adjacency'].append((k, shape, dtype))
        elif 'edge' in name or 'e2e' in name or 'relation' in name:
            candidates['edges'].append((k, shape, dtype))
        elif 'feat' in name or 'x' in name or 'attr' in name or 'emb' in name:
            candidates['features'].append((k, shape, dtype))
        elif 'label' in name or 'y' in name or 'target' in name or 'class' in name or 'gt' in name or 'truth' in name or 'fraud' in name:
            candidates['labels'].append((k, shape, dtype))
        elif 'mask' in name or 'train' in name or 'val' in name or 'test' in name or 'split' in name:
            candidates['masks'].append((k, shape, dtype))
        else:
            candidates['other'].append((k, shape, dtype))
    except Exception:
        pass

for cat, items in candidates.items():
    if items:
        print(f"\n{cat.upper()} candidates:")
        for k, s, d in items:
            print(f"  {k:20s}  shape={s}  dtype={d}")

if hasattr(data, 'close'):
    data.close()

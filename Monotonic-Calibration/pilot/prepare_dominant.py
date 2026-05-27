from scipy.io import loadmat
import scipy.sparse as sp
import numpy as np

FILE_PATH = r"c:\Users\Kshit\Desktop\pilot\Amazon.mat"

data = loadmat(FILE_PATH, struct_as_record=False, squeeze_me=True)
keys = [k for k in data.keys() if not k.startswith('__')]
print("Keys in .mat:", keys)

features = data['features']
label = data['label']

if sp.isspmatrix(features):
    features = features.toarray()
else:
    features = np.asarray(features)

label = np.asarray(label).ravel()

print(f"\nfeatures shape : {features.shape}, dtype: {features.dtype}")
print(f"label   shape  : {label.shape}, dtype: {label.dtype}")
print(f"label classes  : {np.unique(label)} -> counts: {np.bincount(label.astype(int))}")

candidates = ['homo', 'net_upu', 'net_usu', 'net_uvu']
print("\nAdjacency Candidate Comparison")

adj_stats = []
for name in candidates:
    mat = data[name]
    if not sp.isspmatrix(mat):
        mat = sp.csr_matrix(mat)
    else:
        mat = mat.tocsr()

    n_nodes = mat.shape[0]
    nnz = mat.nnz
    density = nnz / (n_nodes * n_nodes)
    symmetric = (mat != mat.T).nnz == 0
    self_loops = mat.diagonal().sum() > 0
    avg_degree = nnz / n_nodes

    adj_stats.append({
        'name': name,
        'shape': mat.shape,
        'nnz': nnz,
        'density': density,
        'symmetric': symmetric,
        'self_loops': self_loops,
        'avg_degree': avg_degree,
        'matrix': mat,
    })

    print(f"\n{name}:")
    print(f"  shape      : {mat.shape}")
    print(f"  nnz        : {nnz}")
    print(f"  density    : {density:.6f}")
    print(f"  symmetric  : {symmetric}")
    print(f"  self-loops : {self_loops}")
    print(f"  avg degree : {avg_degree:.2f}")

print("\nRecommendation")
best = None
best_score = -1
for s in adj_stats:
    score = 0
    if s['symmetric']:
        score += 10
    if s['self_loops']:
        score += 5
    score += min(s['avg_degree'], 20)
    if s['name'] == 'homo':
        score += 15
    if score > best_score:
        best_score = score
        best = s

print(f"Selected adjacency: {best['name']}")
print(f"  score={best_score} (sym={best['symmetric']}, loops={best['self_loops']}, avg_deg={best['avg_degree']:.2f})")

print("\nClean Graph Object")
adj = best['matrix']

if not best['symmetric']:
    print("  -> symmetrising")
    adj = adj + adj.T
    adj = adj.tocsr()
    adj.eliminate_zeros()

if not best['self_loops']:
    print("  -> adding self-loops")
    adj = adj + sp.eye(adj.shape[0], format='csr')
    adj.eliminate_zeros()
else:
    print("  -> self-loops present")

print("  -> min-max normalising features")
feat_min = features.min(axis=0)
feat_max = features.max(axis=0)
feat_range = feat_max - feat_min
feat_range[feat_range == 0] = 1.0
features_norm = (features - feat_min) / feat_range

graph = {
    'adjacency': adj,
    'features': features_norm,
    'labels': label,
    'num_nodes': adj.shape[0],
    'num_features': features_norm.shape[1],
    'num_edges': adj.nnz,
}

print(f"\n  num_nodes    : {graph['num_nodes']}")
print(f"  num_edges    : {graph['num_edges']}")
print(f"  num_features : {graph['num_features']}")
print(f"  adjacency    : {type(graph['adjacency']).__name__} {graph['adjacency'].shape}")
print(f"  features     : {graph['features'].shape}  (min={graph['features'].min():.4f}, max={graph['features'].max():.4f})")
print(f"  labels       : {graph['labels'].shape}  (fraud rate={graph['labels'].mean()*100:.2f}%)")

print("\nValidation")
assert graph['adjacency'].shape == (graph['num_nodes'], graph['num_nodes'])
assert graph['features'].shape[0] == graph['num_nodes']
assert graph['labels'].shape[0] == graph['num_nodes']
print("All shapes consistent.")

degrees = np.array(graph['adjacency'].sum(axis=1)).ravel()
isolated = (degrees == 0).sum()
if isolated > 0:
    print(f"WARNING: {isolated} isolated nodes")
else:
    print("No isolated nodes.")

print("\nSummary for DOMINANT pilot")
print(f"Adjacency : {best['name']} (symmetrised + self-loops)")
print(f"Shape     : {graph['adjacency'].shape}")
print(f"Features  : {graph['features'].shape}")
print(f"Labels    : {graph['labels'].shape}")

import csv
import time

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, average_precision_score
from scipy.io import loadmat

FILE_PATH = r"c:\Users\Kshit\Desktop\pilot\Amazon.mat"
data = loadmat(FILE_PATH, struct_as_record=False, squeeze_me=True)

features = data['features']
if sp.isspmatrix(features):
    features = features.toarray()
features = np.asarray(features)

label = np.asarray(data['label']).ravel()

adj = data['homo']
if not sp.isspmatrix(adj):
    adj = sp.csr_matrix(adj)
else:
    adj = adj.tocsr()

if (adj != adj.T).nnz != 0:
    adj = adj + adj.T
    adj = adj.tocsr()
    adj.eliminate_zeros()

adj = adj + sp.eye(adj.shape[0], format='csr')
adj.eliminate_zeros()

feat_min = features.min(axis=0)
feat_max = features.max(axis=0)
feat_range = feat_max - feat_min
feat_range[feat_range == 0] = 1.0
features = (features - feat_min) / feat_range

num_nodes = adj.shape[0]
num_features = features.shape[1]

def normalize_adj(adj):
    adj = adj + sp.eye(adj.shape[0])
    rowsum = np.array(adj.sum(1)).ravel()
    d_inv_sqrt = np.power(rowsum, -0.5)
    d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.
    d_mat_inv_sqrt = sp.diags(d_inv_sqrt)
    return d_mat_inv_sqrt.dot(adj).dot(d_mat_inv_sqrt).tocoo()

adj_norm = normalize_adj(adj)
adj_norm = torch.sparse_coo_tensor(
    np.vstack((adj_norm.row, adj_norm.col)),
    adj_norm.data.astype(np.float32),
    torch.Size(adj_norm.shape)
)

features_tensor = torch.FloatTensor(features)
labels_tensor = torch.FloatTensor(label)

class GCNLayer(nn.Module):
    def __init__(self, in_dim, out_dim):
        super(GCNLayer, self).__init__()
        self.linear = nn.Linear(in_dim, out_dim)

    def forward(self, x, adj):
        support = self.linear(x)
        out = torch.sparse.mm(adj, support)
        return out

class DOMINANT(nn.Module):
    def __init__(self, nfeat, nhid, nclass):
        super(DOMINANT, self).__init__()
        self.gc1 = GCNLayer(nfeat, nhid)
        self.gc2 = GCNLayer(nhid, nclass)
        self.attr_decoder1 = nn.Linear(nclass, nhid)
        self.attr_decoder2 = nn.Linear(nhid, nfeat)
        self.struct_decoder = nn.Linear(nclass, nhid)

    def encode(self, x, adj):
        h1 = F.relu(self.gc1(x, adj))
        h2 = self.gc2(h1, adj)
        return h2

    def decode_attr(self, z):
        h1 = F.relu(self.attr_decoder1(z))
        h2 = self.attr_decoder2(h1)
        return h2

    def decode_struct(self, z):
        h = self.struct_decoder(z)
        adj_recon = torch.sigmoid(torch.mm(h, h.t()))
        return adj_recon

    def forward(self, x, adj):
        z = self.encode(x, adj)
        attr_recon = self.decode_attr(z)
        struct_recon = self.decode_struct(z)
        return attr_recon, struct_recon

HIDDEN_DIM = 64
EMBED_DIM = 32
EPOCHS = 200
LR = 5e-3
ALPHA = 0.8

model = DOMINANT(num_features, HIDDEN_DIM, EMBED_DIM)
optimizer = torch.optim.Adam(model.parameters(), lr=LR)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = model.to(device)
features_tensor = features_tensor.to(device)
adj_norm = adj_norm.to(device)
labels_tensor = labels_tensor.to(device)

def loss_func(adj, attr_recon, struct_recon, alpha):
    diff_attr = torch.mean(torch.pow(attr_recon - features_tensor, 2), dim=1)
    attr_loss = torch.mean(diff_attr)
    diff_struct = -adj.to_dense() * torch.log(struct_recon + 1e-10) - \
                  (1 - adj.to_dense()) * torch.log(1 - struct_recon + 1e-10)
    struct_loss = torch.mean(diff_struct)
    return alpha * attr_loss + (1 - alpha) * struct_loss, diff_attr, diff_struct.mean(dim=1)

print("Training DOMINANT")
print(f"Device     : {device}")
print(f"Nodes      : {num_nodes}")
print(f"Features   : {num_features}")
print(f"Hidden dim : {HIDDEN_DIM}")
print(f"Embed dim  : {EMBED_DIM}")
print(f"Epochs     : {EPOCHS}")
print(f"LR         : {LR}")
print(f"Alpha      : {ALPHA}")

loss_history = []
model.train()
start_time = time.time()

for epoch in range(EPOCHS):
    optimizer.zero_grad()
    attr_recon, struct_recon = model(features_tensor, adj_norm)
    loss, attr_error, struct_error = loss_func(adj_norm, attr_recon, struct_recon, ALPHA)
    loss.backward()
    optimizer.step()
    loss_history.append(loss.item())
    if (epoch + 1) % 20 == 0 or epoch == 0:
        print(f"Epoch {epoch+1:03d}/{EPOCHS} | Loss: {loss.item():.6f}")

elapsed = time.time() - start_time
print(f"\nTraining completed in {elapsed:.2f}s")

model.eval()
with torch.no_grad():
    attr_recon, struct_recon = model(features_tensor, adj_norm)
    attr_error = torch.mean(torch.pow(attr_recon - features_tensor, 2), dim=1)
    adj_dense = torch.FloatTensor(adj.toarray()).to(device)
    struct_error = -adj_dense * torch.log(struct_recon + 1e-10) - \
                   (1 - adj_dense) * torch.log(1 - struct_recon + 1e-10)
    struct_error = torch.mean(struct_error, dim=1)
    scores = ALPHA * attr_error + (1 - ALPHA) * struct_error
    scores = scores.cpu().numpy()

labels_np = labels_tensor.cpu().numpy()
roc_auc = roc_auc_score(labels_np, scores)
ap = average_precision_score(labels_np, scores)

print(f"\nROC-AUC : {roc_auc:.6f}")
print(f"AP      : {ap:.6f}")
print(f"Min  : {scores.min():.6f}")
print(f"Max  : {scores.max():.6f}")
print(f"Mean : {scores.mean():.6f}")
print(f"Std  : {scores.std():.6f}")

csv_path = r"c:\Users\Kshit\Desktop\pilot\anomaly_scores.csv"
with open(csv_path, 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['node_id', 'raw_score', 'label'])
    for i in range(num_nodes):
        writer.writerow([i, f"{scores[i]:.8f}", int(labels_np[i])])

print(f"\nScores saved to: {csv_path}")

print(f"\nModel status : Trained ({EPOCHS} epochs)")
print(f"ROC-AUC      : {roc_auc:.6f}")
print(f"AP           : {ap:.6f}")
print(f"CSV path     : {csv_path}")

print("\nFirst 10 raw scores:")
for i in range(min(10, num_nodes)):
    print(f"  node {i:5d} | score={scores[i]:.8f} | label={int(labels_np[i])}")

print("\nLoss history (every 20 epochs):")
for i in range(0, EPOCHS, 20):
    print(f"  Epoch {i+1:3d}: {loss_history[i]:.6f}")

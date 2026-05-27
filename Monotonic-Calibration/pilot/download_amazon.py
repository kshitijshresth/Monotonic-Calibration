import dgl
import numpy as np

dataset = dgl.data.FraudAmazonDataset()
graph = dataset[0]

x = graph.ndata['feature'].numpy()
y = graph.ndata['label'].numpy()

src, dst = graph.edges(etype='also_bought')
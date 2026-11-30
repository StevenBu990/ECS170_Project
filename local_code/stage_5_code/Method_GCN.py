'''
GCN for node classification (Kipf & Welling, 2017): two graph convolution layers, H' = A_hat @ H @ W.
'''
from local_code.base_class.method import method
import torch
from torch import nn


class GraphConvolution(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(in_dim, out_dim))
        self.bias = nn.Parameter(torch.zeros(out_dim))
        nn.init.xavier_uniform_(self.weight)          # Glorot initialization, as in the GCN paper

    def forward(self, x, adj):                        # x: (n_nodes, in_dim), adj: sparse (n_nodes, n_nodes)
        support = x @ self.weight
        out = torch.sparse.mm(adj, support)
        return out + self.bias


class Method_GCN(method, nn.Module):
    def __init__(self, mName, mDescription, in_dim, n_classes, hidden_dim=16, dropout=0.5):
        method.__init__(self, mName, mDescription)
        nn.Module.__init__(self)
        self.gc1 = GraphConvolution(in_dim, hidden_dim)
        self.gc2 = GraphConvolution(hidden_dim, n_classes)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, adj):
        x = self.dropout(x)
        x = torch.relu(self.gc1(x, adj))
        x = self.dropout(x)
        z0 = self.gc2(x, adj)              # the plain GCN's class scores
        z = z0
        for _ in range(self.prop_steps):
            z = (1 - self.alpha) * torch.sparse.mm(adj, z) + self.alpha * z0
        return z
    
    max_epoch = 200
    learning_rate = 0.01
    weight_decay = 5e-4          # L2 penalty on the weights (GCN paper setting), limits overfitting to 20 labels per class
    wd_first_layer_only = True   # True: weight decay on layer 1 only (GCN paper); False: on all weights
    prop_steps = 0
    alpha = 0.1

    def train_model(self, X, A, y, idx_train, idx_val):
        if self.wd_first_layer_only:
            groups = [{'params': self.gc1.parameters(), 'weight_decay': self.weight_decay},
                      {'params': self.gc2.parameters(), 'weight_decay': 0}]
        else:
            groups = [{'params': self.parameters(), 'weight_decay': self.weight_decay}]
        optimizer = torch.optim.Adam(groups, lr=self.learning_rate)
        loss_function = nn.CrossEntropyLoss()
        self.history = {'epoch': [], 'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': [], 'val_bal_acc': []}

        for epoch in range(self.max_epoch):
            self.train()                                  # dropout on
            optimizer.zero_grad()
            out = self(X, A)
            loss = loss_function(out[idx_train], y[idx_train])
            loss.backward()
            optimizer.step()

            self.eval()                                   # dropout off for measuring
            with torch.no_grad():
                out = self(X, A)
                val_loss = loss_function(out[idx_val], y[idx_val]).item()
                train_acc = (out[idx_train].argmax(1) == y[idx_train]).float().mean().item()
                val_acc = (out[idx_val].argmax(1) == y[idx_val]).float().mean().item()
                pred_val, y_val = out[idx_val].argmax(1), y[idx_val]
                val_bal_acc = torch.stack([(pred_val[y_val == c] == c).float().mean() for c in y_val.unique()]).mean().item()

            self.history['epoch'].append(epoch + 1)
            self.history['train_loss'].append(loss.item())
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_bal_acc'].append(val_bal_acc)
            self.history['val_acc'].append(val_acc)
            if epoch == 0 or (epoch + 1) % 20 == 0:
                print('Epoch', epoch + 1, 'loss:', round(loss.item(), 4), 'train acc:', round(train_acc, 4),
                      'val acc:', round(val_acc, 4))

    def test(self, X, A, idx):
        self.eval()
        with torch.no_grad():
            return self(X, A)[idx].argmax(1)              # predicted class for each requested node

    def run(self):
        g, s = self.data['graph'], self.data['train_test_val']
        X, A, y = g['X'], g['utility']['A'], g['y']
        print('--start training...')
        self.train_model(X, A, y, s['idx_train'], s['idx_val'])
        print('--start testing...')
        pred = self.test(X, A, s['idx_test'])
        return {'pred_y': pred, 'true_y': y[s['idx_test']]}
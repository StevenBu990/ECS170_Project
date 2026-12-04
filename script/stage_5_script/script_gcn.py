from local_code.stage_5_code.Dataset_Loader_Node_Classification import Dataset_Loader
from local_code.stage_5_code.Method_GCN import Method_GCN
from local_code.stage_5_code.Result_Saver import Result_Saver
from local_code.stage_5_code.Setting_Graph import Setting_Graph
from local_code.stage_5_code.Evaluate_Metrics import Evaluate_Metrics
import matplotlib
matplotlib.use('Agg')            # save plots to files instead of opening a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import os
import time

# ---- experiment settings: change these for each run ----
RUN_NAME = 'cora_h64'
DATASET = 'cora'
HIDDEN_DIM = 64
DROPOUT = 0.5
EPOCHS = 200
LEARNING_RATE = 0.01
WEIGHT_DECAY = 5e-3
WD_FIRST_LAYER_ONLY = True     # weight decay on the first layer only (GCN paper) or on all weights
NORMALIZE_FEATURES = True
PROP_STEPS = 20
ALPHA = 0.2                    # share of the GCN's own prediction kept at each propagation step
SEED = 2
# ---------------------------------------------------------

RESULTS_DIR = '../../result/stage_5_result/'
os.makedirs(RESULTS_DIR, exist_ok=True)

# ---- parameter section ----
np.random.seed(SEED)
torch.manual_seed(SEED)

# ---- object initialization section ----
data_obj = Dataset_Loader(dName=DATASET)
data_obj.dataset_name = DATASET
data_obj.dataset_source_folder_path = f'../../data/stage_5_data/{DATASET}'
data_obj.normalize_features = NORMALIZE_FEATURES
data = data_obj.load()                    # load once now to get the sizes (cached for the Setting)
n_features = data['graph']['X'].shape[1]
n_classes = int(data['graph']['y'].max()) + 1

method_obj = Method_GCN('GCN', '', in_dim=n_features, n_classes=n_classes,
                        hidden_dim=HIDDEN_DIM, dropout=DROPOUT)
method_obj.max_epoch = EPOCHS
method_obj.learning_rate = LEARNING_RATE
method_obj.weight_decay = WEIGHT_DECAY
method_obj.wd_first_layer_only = WD_FIRST_LAYER_ONLY
method_obj.prop_steps = PROP_STEPS
method_obj.alpha = ALPHA

result_obj = Result_Saver('saver', '')
result_obj.result_destination_folder_path = f'{RESULTS_DIR}gcn_'
result_obj.result_destination_file_name = RUN_NAME

setting_obj = Setting_Graph('whole graph, class-balanced train / val / test nodes', '')
evaluate_obj = Evaluate_Metrics('accuracy, precision, recall, f1', '')

# ---- running section ----
print('************ Start ************')
setting_obj.prepare(data_obj, method_obj, result_obj, evaluate_obj)
setting_obj.print_setup_summary()
start = time.time()
scores = setting_obj.load_run_save_evaluate()
run_time = time.time() - start
print('************ Test Performance ************')
for name, value in scores.items():
    print(f'{name:20s} {value:.4f}')
print(f'training + testing time: {run_time:.1f} s')

# ---- learning curves ----
h = method_obj.history
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
ax1.plot(h['epoch'], h['train_loss'], label='train', color='#2a78d6')
ax1.plot(h['epoch'], h['val_loss'], label='validation', color='#eb6834')
ax1.set_title('Loss')
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Cross-entropy loss')
ax1.legend()
ax1.grid(True, color='#e4e4e0')
ax2.plot(h['epoch'], h['train_acc'], label='train', color='#2a78d6')
ax2.plot(h['epoch'], h['val_acc'], label='validation', color='#eb6834')
ax2.set_title('Accuracy')
ax2.set_xlabel('Epoch')
ax2.set_ylabel('Accuracy')
ax2.legend()
ax2.grid(True, color='#e4e4e0')
fig.suptitle(f'GCN learning curves ({RUN_NAME})')
fig.tight_layout()
plt.savefig(f'{RESULTS_DIR}gcn_{RUN_NAME}_curves.png', dpi=150)
plt.close(fig)

# ---- record this run (columns can grow; older rows get blanks) ----
pd.DataFrame(h).to_csv(f'{RESULTS_DIR}gcn_{RUN_NAME}_history.csv', index=False)
best = int(np.argmax(h['val_acc']))
row = {'run': RUN_NAME, 'dataset': DATASET, 'seed': SEED, 'hidden_dim': HIDDEN_DIM, 'dropout': DROPOUT,
       'epochs': EPOCHS, 'lr': LEARNING_RATE, 'weight_decay': WEIGHT_DECAY,
       'wd_first_layer_only': WD_FIRST_LAYER_ONLY, 'normalize_features': NORMALIZE_FEATURES,
       'prop_steps': PROP_STEPS, 'alpha': ALPHA, 'time_s': round(run_time, 1),
       'final_train_acc': round(h['train_acc'][-1], 4), 'final_val_acc': round(h['val_acc'][-1], 4), 'final_val_bal_acc': round(h['val_bal_acc'][-1], 4),
       'best_val_acc': round(h['val_acc'][best], 4), 'best_val_epoch': best + 1}
row.update({f'test_{k}': round(float(v), 4) for k, v in scores.items()})
table_path = RESULTS_DIR + 'gcn_experiments.csv'
table = pd.DataFrame([row])
if os.path.exists(table_path):
    table = pd.concat([pd.read_csv(table_path), table], ignore_index=True)
table.to_csv(table_path, index=False)
print('recorded run', RUN_NAME, 'in gcn_experiments.csv')
print('************ Finish ************')

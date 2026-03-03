import os, json
import torch
import torch.nn as nn
import torch.nn.functional as F

import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import train_test_split, KFold
from sklearn.metrics import roc_auc_score
from sklearn.metrics import average_precision_score
from torch.utils.data import Dataset, Subset, DataLoader
import warnings

from utils.Network import RNA_sliding
from utils.Network import sliding_nn
from utils.RPS_data import rps_data_combine as rps_data

import argparse

warnings.filterwarnings("ignore")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

parser = argparse.ArgumentParser(description='train the RNA-llps model')

parser.add_argument(
    '--data',
    type=str,
    default='data/processed/all.pickle',
    help='Path to the processed dataset used for training and testing'
)
parser.add_argument(
    '--dim',
    type=int,
    default=120,
    help='Dimensionality of RNA feature representations'
)
parser.add_argument(
    '--mode',
    type=str,
    default='train',
    choices=['train', 'test'],
    help='Running mode: train (train and evaluate the model) or test (evaluate using a pre-trained model)'
)
parser.add_argument(
    '--epoch',
    type=int,
    default=60,
    help='Number of training epochs(used only in train mode)'
)
parser.add_argument(
    '--model_path',
    type=str,
    default='models/PhaseRNA_trained_all.pt',
    help='Path to the pre-trained model checkpoint (used only in test mode)'
)


args = parser.parse_args()


def train(train_val_dataset, test_dataset, epoch, dim):
    print("Start training RNA_sliding with " + str(device.type))
    kf = KFold(n_splits=5, shuffle=True, random_state=66)
    fold_val_res, fold_test_res = [], []
    loss_fn = nn.BCELoss()
    for fold, (train_idx, val_idx) in enumerate(kf.split(train_val_dataset)):
        print(f"Fold {fold + 1}/{5} start")
        train_subset = Subset(train_val_dataset, train_idx)
        val_subset = Subset(train_val_dataset, val_idx)

        model = RNA_sliding(dim).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0005)
        lr_scheduler = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=1.0, end_factor=0.0, total_iters=epoch)

        best_val_mcc = -1
        best_val_auc = 0
        val_res = {}
        for i in range(epoch):
            train_loss = []    # train_acc = []
            correct_train = 0
            model.train()
            for input, label in train_subset:  # train_loop
                input = input.unsqueeze(0)
                optimizer.zero_grad()
                pred, _ = model(input)
                loss = loss_fn(pred, label)
                loss.backward()
                optimizer.step()
                train_loss.append(loss.tolist())
                correct_train += (pred.round() == label)
            lr_scheduler.step()
            print("next learning rate:", optimizer.param_groups[0]['lr'])
            print("epoch " + str(i) + ": train_loss:" + str(sum(train_loss) / len(train_subset)),
                  " train_acc:" + str(correct_train.item() / len(train_subset)))

            val_probs, val_preds, val_labels, val_loss = [], [], [], []
            model.eval()
            with torch.no_grad():
                for input, label in val_subset:  # val_loop
                    input = input.unsqueeze(0)
                    pred, _ = model(input)
                    loss = loss_fn(pred, label)
                    val_loss.append(loss.tolist())
                    val_probs.append(pred.cpu())
                    val_preds.append(pred.round().cpu())
                    val_labels.append(label.cpu())
            val_acc = sklearn.metrics.accuracy_score(val_labels, val_preds)
            val_mcc = sklearn.metrics.matthews_corrcoef(val_labels, val_preds)
            val_auc = roc_auc_score(val_labels, val_probs)
            print("          val_loss:" + str(sum(val_loss) / len(val_subset)), "  val_acc:" + str(val_acc))
            if val_auc > best_val_auc:
                print("         best val_auc and val_res updated at epoch " + str(i) + "!")
                best_val_auc = val_auc
                val_res = {
                    "precision": sklearn.metrics.precision_score(
                        val_labels, val_preds, average="macro", zero_division=0
                    ),
                    "recall": sklearn.metrics.recall_score(
                        val_labels, val_preds, average="macro", zero_division=0
                    ),
                    "accuracy": val_acc,
                    "f1": sklearn.metrics.f1_score(
                        val_labels, val_preds, average="macro", zero_division=0
                    ),
                    "matthews_correlation": sklearn.metrics.matthews_corrcoef(
                        val_labels, val_preds
                    ),
                    "auc": roc_auc_score(
                        val_labels, val_probs
                    ),
                    "aupr": average_precision_score(
                        val_labels, val_probs
                    )
                }
                print(val_res)
                os.makedirs("./output/model_weight", exist_ok=True)
                torch.save(model.state_dict(), f"./output/model_weight/AttentionNet_bestWeights_fold{fold + 1}.pt")
        fold_val_res.append(val_res)

        # test
        load_checkpoint_path = f"./output/model_weight/AttentionNet_bestWeights_fold{fold + 1}.pt"
        model.load_state_dict(torch.load(load_checkpoint_path))
        print(
            f"Load best val model of fold{fold + 1} from output/model_weight/AttentionNet_bestWeights_fold{fold + 1}.pt for testing")
        model.eval()
        test_probs, test_preds, test_labels = [], [], []
        with torch.no_grad():
            for input, label in test_dataset:
                input = input.unsqueeze(0)
                pred, _ = model(input)
                test_probs.append(pred.cpu())
                test_preds.append(pred.round().cpu())
                test_labels.append(label.cpu())

        test_res = {
            "precision": sklearn.metrics.precision_score(
                test_labels, test_preds, average="macro", zero_division=0
            ),
            "recall": sklearn.metrics.recall_score(
                test_labels, test_preds, average="macro", zero_division=0
            ),
            "accuracy": sklearn.metrics.accuracy_score(test_labels, test_preds),
            "f1": sklearn.metrics.f1_score(
                test_labels, test_preds, average="macro", zero_division=0
            ),
            "matthews_correlation": sklearn.metrics.matthews_corrcoef(
                test_labels, test_preds
            ),
            "auc": roc_auc_score(
                test_labels, test_probs
            ),
            "aupr": average_precision_score(
                test_labels, test_probs
            )
        }
        fold_test_res.append(test_res)
        print(f"fold{fold + 1} test result:", test_res)

    print("All fold val results:", fold_val_res, len(fold_val_res))
    print("All fold test results:", fold_test_res, len(fold_test_res))

    with open('output/val_results.json', 'w') as f1:
        json.dump(fold_val_res, f1, indent=4)
    with open('output/test_results.json', 'w') as f2:
        json.dump(fold_test_res, f2, indent=4)


def test(test_dataset, dim, path):
    print("Start testing RNA_sliding with " + str(device.type))

    model = RNA_sliding(dim).to(device)
    load_checkpoint_path = path
    model.load_state_dict(torch.load(load_checkpoint_path))
    
    model.eval()
    test_probs, test_preds, test_labels = [], [], []
    with torch.no_grad():
        for input, label in test_dataset:
            input = input.unsqueeze(0)
            pred, _ = model(input)
            test_probs.append(pred.cpu())
            test_preds.append(pred.round().cpu())
            test_labels.append(label.cpu())

    test_res = {
        "precision": sklearn.metrics.precision_score(
            test_labels, test_preds, average="macro", zero_division=0
        ),
        "recall": sklearn.metrics.recall_score(
            test_labels, test_preds, average="macro", zero_division=0
        ),
        "accuracy": sklearn.metrics.accuracy_score(test_labels, test_preds),
        "f1": sklearn.metrics.f1_score(
            test_labels, test_preds, average="macro", zero_division=0
        ),
        "matthews_correlation": sklearn.metrics.matthews_corrcoef(
            test_labels, test_preds
        ),
        "auc": roc_auc_score(
            test_labels, test_probs
        ),
        "aupr": average_precision_score(
            test_labels, test_probs
        )
    }
    print("Final test performance:")
    for k, v in test_res.items():
        print(f"\t{k}: {v:.4f}")


if __name__ == "__main__":
    train_df = pd.read_pickle(args.data)

    data = [torch.tensor(embedding, dtype=torch.float) for embedding in train_df['embeddings'].values]
    label = [torch.tensor(label, dtype=torch.float) for label in train_df['label'].values]

    train_val_data, test_data, train_val_label, test_label = train_test_split(
        data, label, test_size=0.1, random_state=42, stratify=label
    )

    train_val_dataset = rps_data(train_val_data, train_val_label)
    test_dataset = rps_data(test_data, test_label)

    if args.mode == 'train':
        train(train_val_dataset, test_dataset, args.epoch, args.dim)
    
    elif args.mode == 'test':
        test(test_dataset, args.dim, args.model_path)
        
    else:
        raise ValueError(f"Unsupported mode: {args.mode}")
    

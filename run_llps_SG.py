import os
import torch
import torch.nn as nn

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import ttest_ind

import random
import sklearn
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from sklearn.metrics import average_precision_score
from Bio import SeqIO
import warnings

from utils.Network import RNA_sliding
from utils.RPS_data import rps_data_fasta as rps_data
from R_BERT import get_embeddings
from utils.util import predict_scores

import argparse

warnings.filterwarnings("ignore")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

parser = argparse.ArgumentParser(description='train the RNA-llps model')

parser.add_argument(
    '--posi',
    type=str,
    default=f'data/SG/enriched_RNA.fa',
    help='File path to the positive dataset'
)
parser.add_argument(
    '--nega',
    type=str,
    default=f'data/SG/control_RNA.fa',
    help='File path to the negative dataset'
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
    default=100,
    help='Number of training epochs(used only in train mode)'
)
parser.add_argument(
    '--model_path',
    type=str,
    default='models/PhaseRNA_trained_SG.pt',
    help='Path to the pre-trained model checkpoint (used only in test mode)'
)


args = parser.parse_args()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def rna_embeddings(sequence):
    max_len = 600
    sequence_seq = []

    for i in range(0, len(sequence), max_len):
        sub_sequence = sequence[i:i + max_len]
        sub_sequence = [sub_sequence]
        sub_result = get_embeddings(sub_sequence, 'path/weight')
        sequence_seq.extend(sub_result[0])

    return sequence_seq


def read_fasta_and_create_dataset(fasta_file, label):
    sequences = []
    labels = []
    allowed = "ACGUT"

    for record in SeqIO.parse(fasta_file, "fasta"):
        if is_only_letters(str(record.seq), allowed):
            emb = rna_embeddings(str(record.seq))
            emb = torch.tensor(emb, dtype=torch.float)
            sequences.append(emb)
            label = torch.tensor(label, dtype=torch.float)
            labels.append(label)

    dataset = rps_data(sequences, labels)
    return dataset


def is_only_letters(s, allowed_letters):
    return set(s.lower()).issubset(set(allowed_letters.lower()))


def shuffle_and_concat_datasets(datasets):
    all_data = []
    all_labels = []
    for dataset in datasets:
        for data, label in dataset:
            all_data.append(data)
            all_labels.append(label)

    combined = list(zip(all_data, all_labels))
    random.shuffle(combined)

    shuffled_data, shuffled_labels = zip(*combined)

    return rps_data(list(shuffled_data), list(shuffled_labels))


def split_dataset_with_train_test_split(dataset, test_size=0.2):
    data = [item[0] for item in dataset]
    labels = [item[1] for item in dataset]

    train_data, test_data, train_labels, test_labels = train_test_split(data, labels, test_size=test_size,
                                                                        random_state=42)

    train_dataset = rps_data(train_data, train_labels)
    test_dataset = rps_data(test_data, test_labels)

    return train_dataset, test_dataset


def train(train_dataset, test_dataset, epoch, dim, model_path):
    print("Start training RNA_sliding with " + str(device.type))
    loss_fn = nn.BCELoss()

    model = RNA_sliding(dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=0.0005)
    lr_scheduler = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=1.0, end_factor=0.0, total_iters=epoch)

    best_test_mcc = -1
    for i in range(epoch):
        train_loss = []  # train_acc = []
        correct_train = 0
        model.train()
        for input, label in train_dataset:  # train_loop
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
        print("epoch " + str(i) + ": train_loss:" + str(sum(train_loss) / len(train_dataset)),
              " train_acc:" + str(correct_train.item() / len(train_dataset)))

        test_probs, test_preds, test_labels, test_loss = [], [], [], []
        model.eval()
        with torch.no_grad():
            for input, label in test_dataset:  # test_loop
                input = input.unsqueeze(0)
                pred, _ = model(input)
                loss = loss_fn(pred, label)
                test_loss.append(loss.tolist())
                test_probs.append(pred.cpu())
                test_preds.append(pred.round().cpu())
                test_labels.append(label.cpu())
        test_acc = sklearn.metrics.accuracy_score(test_labels, test_preds)
        test_mcc = sklearn.metrics.matthews_corrcoef(test_labels, test_preds)
        print("          test_loss:" + str(sum(test_loss) / len(test_dataset)), "  test_acc:" + str(test_acc))
        if test_mcc > best_test_mcc:
            print("         best test_acc and test_res updated at epoch " + str(i) + "!")
            best_test_mcc = test_mcc
            test_res = {
                "precision": sklearn.metrics.precision_score(
                    test_labels, test_preds, average="macro", zero_division=0
                ),
                "recall": sklearn.metrics.recall_score(
                    test_labels, test_preds, average="macro", zero_division=0
                ),
                "accuracy": test_acc,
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
            print(test_res)
            os.makedirs("./output/SG", exist_ok=True)
            torch.save(model.state_dict(), model_path)


def test(test_dataset, dim, model_path):
    print("Start testing RNA_sliding with " + str(device.type))

    model = RNA_sliding(dim).to(device)
    load_checkpoint_path = model_path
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
    set_seed()

    positive = read_fasta_and_create_dataset(args.posi, 1)
    negative = read_fasta_and_create_dataset(args.nega, 0)

    combined_dataset = shuffle_and_concat_datasets([positive, negative])

    train_dataset, test_dataset = split_dataset_with_train_test_split(combined_dataset)

    if args.mode == 'train':
        train(train_dataset, test_dataset, args.epoch, args.dim, args.model_path)
    
    elif args.mode == 'test':
        test(test_dataset, args.dim, args.model_path)
        
    else:
        raise ValueError(f"Unsupported mode: {args.mode}")


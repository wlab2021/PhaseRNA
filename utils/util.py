import torch
import pandas as pd

from utils.Network import SCAN
from utils.Network import RNA_sliding
from utils.RPS_data import rps_data_combine as rps_data
from R_BERT import get_embeddings

import argparse

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

dim = 120
weight_path = 'models/PhaseRNA_trained_all.pt'


def predict(sequence, path=None):
    sequence_seq = []
    max_len = 600

    for i in range(0, len(sequence), max_len):
        sub_sequence = sequence[i:i + max_len]
        sub_sequence = [sub_sequence]
        sub_result = get_embeddings(sub_sequence, 'path/weight')
        sequence_seq.extend(sub_result[0])

    data = torch.tensor(sequence_seq, dtype=torch.float).to(device)

    if path:
        weight_path = path

    model = RNA_sliding(input_dim=dim).to(device)
    model.load_state_dict(torch.load(weight_path))
    
    model.eval()
    with torch.no_grad():
        input = data.unsqueeze(0)
        max_attention_score, attention_scores = model(input)
    
    return max_attention_score.item()


def predict_scores(sequence, path=None):
    sequence_seq = []
    max_len = 600

    for i in range(0, len(sequence), max_len):
        sub_sequence = sequence[i:i + max_len]
        sub_sequence = [sub_sequence]
        sub_result = get_embeddings(sub_sequence, 'path/weight')
        sequence_seq.extend(sub_result[0])

    data = torch.tensor(sequence_seq, dtype=torch.float).to(device)

    if path:
        weight_path = path

    model = RNA_sliding(input_dim=dim).to(device)
    model.load_state_dict(torch.load(weight_path))
    
    model.eval()
    with torch.no_grad():
        input = data.unsqueeze(0)
        max_attention_score, attention_scores = model(input)
    
    return attention_scores.tolist()


def predict_all(sequence, path=None):
    sequence_seq = []
    max_len = 600

    for i in range(0, len(sequence), max_len):
        sub_sequence = sequence[i:i + max_len]
        sub_sequence = [sub_sequence]
        sub_result = get_embeddings(sub_sequence, 'path/weight')
        sequence_seq.extend(sub_result[0])

    data = torch.tensor(sequence_seq, dtype=torch.float).to(device)

    if path:
        weight_path = path

    model = RNA_sliding(input_dim=weight_path).to(device)
    model.load_state_dict(torch.load(weight_path))
    
    model.eval()
    with torch.no_grad():
        input = data.unsqueeze(0)
        max_attention_score, attention_scores = model(input)
    
    return max_attention_score.item(), attention_scores.tolist()
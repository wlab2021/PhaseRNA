import random
import numpy as np
import math
import torch
import torch.optim as optim
from utils.rna_encoder import R_DATA
from utils.bert import get_config, BertModel, BertForPreTraining

random.seed(10)
torch.manual_seed(1234)
np.random.seed(1234)


class R_BERT:

    def __init__(self, config):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

    def model_device(self, model):
        model.to(self.device)
        if self.device == 'cuda':
            model = torch.nn.DataParallel(model)  # make parallel
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        return model

    # make feature for rna seqquence
    def make_feature(self, model, dataloader, seqs):
        model.eval()
        torch.backends.cudnn.benchmark = True
        encoding = []
        for batch in dataloader:
            data, label, seq_len = batch
            inputs = data.to(self.device)
            prediction_scores, prediction_scores_ss, encoded_layers = model(inputs)
            encoding.append(encoded_layers.cpu().detach().numpy())
        encoding = np.concatenate(encoding, 0)

        embedding = []
        for e, seq in zip(encoding, seqs):
            embedding.append(e[1:len(seq)+1].tolist())

        return embedding

    # make feature for the [seq] label
    def make_feature_label(self, model, dataloader, seqs):
        model.eval()
        torch.backends.cudnn.benchmark = True
        encoding = []
        for batch in dataloader:
            data, label, seq_len = batch
            inputs = data.to(self.device)
            prediction_scores, prediction_scores_ss, encoded_layers = model(inputs)
            encoding.append(encoded_layers.cpu().detach().numpy())
        encoding = np.concatenate(encoding, 0)

        embedding = []
        for e, seq in zip(encoding, seqs):
            embedding.append(e[0].tolist())

        return embedding


def objective(config):
    config.hidden_size = config.num_attention_heads * config.multiple
    train = R_BERT(config)
    model = BertModel(config)
    model = BertForPreTraining(config, model)
    model = train.model_device(model)
    # model.load_state_dict(torch.load(r'path\output\weight))
    # model.load_state_dict(torch.load(r'path\R_bert_model'))
    optimizer = optim.AdamW([{'params': model.parameters(), 'lr': config.adam_lr}])
    return model, optimizer, train, config


def handle_seqs(rna_seqs):
    rna_seqs = [seq.replace('.', '').upper().replace('T', 'U') for seq in rna_seqs]
    return rna_seqs


def get_embeddings(rna_seqs, path='path/weight', R_model=None, R_data=None, R_train=None):
    rna_seqs = handle_seqs(rna_seqs)

    if not R_model:
        R_config = get_config(file_path="./bert_config.json")
        R_data = R_DATA(R_config)
        R_model, R_optimizer, R_train, R_config = objective(R_config)
        R_model.load_state_dict(torch.load(path))
        # R_model.load_state_dict(torch.load(r'path\output\weight'))

    seqs, label, test_dl = R_data.load_data_EMB(rna_seqs)
    embeddings = R_train.make_feature(R_model, test_dl, seqs)

    # embeddings = [torch.tensor(data) for data in embeddings]
    return embeddings


def get_embeddings_label(rna_seqs, R_model=None, R_data=None, R_train=None):
    rna_seqs = handle_seqs(rna_seqs)

    if not R_model:
        R_config = get_config(file_path="./bert_config.json")
        R_data = R_DATA(R_config)
        R_model, R_optimizer, R_train, R_config = objective(R_config)
        R_model.load_state_dict(torch.load(r'path/weight'))
        # R_model.load_state_dict(torch.load(r'path\output\weight'))

    seqs, label, test_dl = R_data.load_data_EMB(rna_seqs)
    embeddings = R_train.make_feature_label(R_model, test_dl, seqs)

    # embeddings = [torch.tensor(data) for data in embeddings]
    return embeddings

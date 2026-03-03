import numpy as np
import random
from Bio import SeqIO
import torch
from torchvision import transforms
import copy
import itertools
import os


class R_DATA:
    def __init__(self, config):
        self.max_length = config.max_position_embeddings
        self.batch_size = 40
        self.mag = 1

    def load_data_EMB(self, seqs):
        num_seqs = len(seqs)
        family = [0] * num_seqs
        seqs_len = np.tile(np.array([len(i) for i in seqs]), self.mag)
        k = 1
        kmer_seqs = kmer(seqs, k)
        masked_seq, low_seq = mask(kmer_seqs, rate=0, mag=self.mag)
        kmer_dict = make_dict(k)
        swap_kmer_dict = {v: k for k, v in kmer_dict.items()}
        masked_seq = [['CLS'] + sub_rna + ['SEQ'] for sub_rna in masked_seq]
        low_seq = [['CLS'] + sub_rna + ['SEQ'] for sub_rna in low_seq]
        masked_seq = np.array(convert(masked_seq, kmer_dict, self.max_length))
        low_seq = np.array(convert(low_seq, kmer_dict, self.max_length))

        ds_MLM_SFP_ALIGN = RNADataset("SHOW", low_seq, masked_seq, family, seqs_len)
        dl_MLM_SFP_ALIGN = torch.utils.data.DataLoader(ds_MLM_SFP_ALIGN, self.batch_size, shuffle=False)
        return seqs, low_seq, dl_MLM_SFP_ALIGN


# one-hot: base:1 && others:0
def onehot_seq(gapped_seq, pad_max_length):
    gapped_seq = [list(i.translate(str.maketrans({'-': "0", '.': "0", 'A': "1", 'U': "1", 'G': "1", 'C': "1"}))) for i
                  in gapped_seq]
    gapped_seq = [list(map(lambda x: int(x), s)) for s in gapped_seq]
    gapped_seq = np.array([np.pad(s, (0, pad_max_length - len(s))) for s in gapped_seq])
    return gapped_seq


def kmer(seqs, k=1):
    kmer_seqs = []
    for seq in seqs:
        kmer_seq = []
        for i in range(len(seq)):
            if i <= len(seq) - k:
                kmer_seq.append(seq[i:i + k])
        kmer_seqs.append(kmer_seq)
    return kmer_seqs


def mask(seqs, rate=0.2, mag=1):
    seq = []
    masked_seq = []
    label = []
    for i in range(mag):
        seqs2 = copy.deepcopy(seqs)
        for s in seqs2:
            label.append(copy.copy(s))
            mask_num = int(len(s) * rate)
            all_change_index = np.array(random.sample(range(len(s)), mask_num))
            mask_index, base_change_index, no_change_index = np.split(
                all_change_index,
                [int(mask_num * 0.80), int(mask_num * 0.90)]
            )
            for i in list(mask_index):
                s[i] = "MASK"
            for i in list(base_change_index):
                s[i] = random.sample(('A', 'U', 'G', 'C'), 1)[0]
            masked_seq.append(s)
    return masked_seq, label


def seq_label(seqs):
    return seqs


def convert(seqs, kmer_dict, max_length):
    seq_num = []
    if not max_length:
        max_length = max([len(i) for i in seqs])
    for s in seqs:
        convered_seq = [kmer_dict[i] for i in s] + [0] * (max_length - len(s))
        seq_num.append(convered_seq)
    return seq_num


def make_dict(k=3):
    # seq to num 
    l = ["A", "U", "G", "C"]
    kmer_list = [''.join(v) for v in list(itertools.product(l, repeat=k))]
    kmer_list.insert(0, "N")
    kmer_list.insert(0, "SEQ")
    kmer_list.insert(0, "CLS")
    dic = {kmer: i + 1 for i, kmer in enumerate(kmer_list)}
    return dic


def remove(lst, k):
    return [x for x in lst if x != k]


class RNADataset(torch.utils.data.Dataset):
    def __init__(self, train_type, low_seq, masked_seq, family, seq_len, low_seq_1=None, masked_seq_1=None,
                 family_1=None, seq_len_1=None, common_index=None, common_index_1=None):
        self.train_type = train_type
        self.data_num = len(low_seq)
        self.low_seq = low_seq
        self.low_seq_1 = low_seq_1
        self.masked_seq = masked_seq
        self.masked_seq_1 = masked_seq_1
        self.family = family
        self.family_1 = family_1
        self.seq_len = seq_len
        self.seq_len_1 = seq_len_1
        self.common_index = common_index
        self.common_index_1 = common_index_1

    def __len__(self):
        return self.data_num

    def __getitem__(self, idx):
        if self.train_type == "MLM" or self.train_type == "SSA" or self.train_type == "RFP":
            out_low_seq = self.low_seq[idx]
            out_masked_seq = self.masked_seq[idx]
            out_family = self.family[idx]
            out_seq_len = self.seq_len[idx]
            out_low_seq_1 = self.low_seq_1[idx]
            out_masked_seq_1 = self.masked_seq_1[idx]
            out_family_1 = self.family_1[idx]
            out_seq_len_1 = self.seq_len_1[idx]
            return out_low_seq, out_masked_seq, out_family, out_seq_len, out_low_seq_1, out_masked_seq_1, out_family_1, out_seq_len_1
        else:
            out_low_seq = self.low_seq[idx]
            out_family = self.family[idx]
            out_seq_len = self.seq_len[idx]
            return out_low_seq, out_family, out_seq_len

import numpy as np
import pandas as pd

from R_BERT import get_embeddings

import argparse

parser = argparse.ArgumentParser(description='RNA embedding')

parser.add_argument(
    '--data',
    type=str,
    default='data/raw/all.xlsx',
    help='the path of the test data'
)
parser.add_argument(
    '--path',
    type=str,
    default='path/weight',
    help='the path of the trained model'
)
parser.add_argument(
    '--saved',
    type=str,
    default='data/processed/all.pickle',
    help='the path of the saved data'
)

args = parser.parse_args()

def mean_pooling(feature_vector, d=256):
    L = len(feature_vector)
    split_size = L // d
    result = [np.mean(feature_vector[i * split_size:(i + 1) * split_size]) for i in range(d)]
    return result


def data_generate(df, seq_name, mode):
    data_seq = []
    max_len = 600

    for name, sequence in zip(df['id'], df[seq_name]):
        sequence_seq = []

        for i in range(0, len(sequence), max_len):
            sub_sequence = sequence[i:i + max_len]
            sub_sequence = [sub_sequence]
            sub_result = get_embeddings(sub_sequence, 'path/weight')
            sequence_seq.extend(sub_result[0])

        data_seq.append(sequence_seq)

    df[mode] = data_seq
    return df


if __name__ == '__main__':
    xlsx_file = args.data
    df = pd.read_excel(xlsx_file)

    data_seq = []
    data_pool = []
    max_len = 600

    for name, sequence in zip(df['id'], df['sequence']):
        sequence_seq = []

        for i in range(0, len(sequence), max_len):
            sub_sequence = sequence[i:i + max_len]
            sub_sequence = [sub_sequence]
            sub_result = get_embeddings(sub_sequence, args.path)
            sequence_seq.extend(sub_result[0])

        data_seq.append(sequence_seq)
        print(f"RNA {name} embedding finished!")

    df['embeddings'] = data_seq
    df.to_pickle(args.saved)
    print(df.head())

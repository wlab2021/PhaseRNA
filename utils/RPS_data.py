import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, Subset, DataLoader

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# Define the custom dataset class ( combine )
class rps_data_combine(Dataset):
    def __init__(self, sequences, labels):
        self.sequences = sequences
        self.labels = labels

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, i):
        return self.sequences[i].to(device), self.labels[i].to(device)


# Define the custom dataset class ( fasta )
class rps_data_fasta(Dataset):
    def __init__(self, sequences, labels):
        self.sequences = sequences
        # print(self.data.size(),self.data)
        self.labels = labels

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, i):
        return self.sequences[i].to(device), self.labels[i].to(device)

        
# Define the custom dataset class ( split )
class rps_data_split(Dataset):
    def __init__(self, df):
        self.sequences = [torch.tensor(embedding, dtype=torch.float) for embedding in df['embeddings'].values]
        # print(self.data.size(),self.data)
        self.labels = [torch.tensor(label, dtype=torch.float) for label in df['label'].values]

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, i):
        return self.sequences[i].to(device), self.labels[i].to(device)
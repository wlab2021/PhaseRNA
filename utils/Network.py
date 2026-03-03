import torch
import torch.nn as nn
import torch.nn.functional as F


class RNA_sliding(nn.Module):
    def __init__(self, input_dim=64, hidden_dim=20, window_sizes=[512, 256, 128]):
        super(RNA_sliding, self).__init__()

        self.window_sizes = window_sizes
        self.mlp_blocks = nn.ModuleList()
        
        for window_size in window_sizes:
            padding = (window_size - 1) // 2
            self.mlp_blocks.append(
                nn.Sequential(
                    nn.AvgPool1d(kernel_size=window_size - 1, stride=1, padding=padding),
                    nn.MaxPool1d(kernel_size=window_size - 1, stride=1, padding=padding),
                    nn.Conv1d(input_dim, hidden_dim, kernel_size=3, dilation=2, padding=2),
                    nn.LeakyReLU(),
                    SelfGatedAttention(hidden_dim),
                    nn.Conv1d(hidden_dim, 5, kernel_size=1),
                    nn.LeakyReLU(),
                    nn.Conv1d(5, 1, kernel_size=1),
                    nn.Sigmoid()
                )
            )

    def forward(self, x):
        x = x.permute(0, 2, 1)

        attention_scores = []
        for mlp in self.mlp_blocks:
            score = mlp(x).squeeze(1)  # (batch_size, seq_len)
            attention_scores.append(score)

        attention_scores = torch.stack(attention_scores, dim=-1).mean(dim=-1)

        # weighted_sum = logsumexp_pooling(attention_scores)

        attention_weights = F.softmax(attention_scores, dim=1)
        weighted_sum = (attention_weights * attention_scores).sum(dim=1)
        # weighted_sum = torch.amax(attention_scores, dim=1)

        return weighted_sum.squeeze(), attention_scores.squeeze()


class SCAN(nn.Module):
    def __init__(self, input_dim=64, hidden_dim=20, window_sizes=[32, 16, 8]):
        super(SCAN, self).__init__()

        self.window_sizes = window_sizes
        self.mlp_blocks = nn.ModuleList()
        
        for window_size in window_sizes:
            padding = (window_size - 1) // 2
            self.mlp_blocks.append(
                nn.Sequential(
                    nn.AvgPool1d(kernel_size=window_size - 1, stride=1, padding=padding),
                    nn.MaxPool1d(kernel_size=window_size - 1, stride=1, padding=padding),
                    nn.Conv1d(input_dim, hidden_dim, kernel_size=3, dilation=2, padding=2),
                    nn.LeakyReLU(),
                    SelfGatedAttention(hidden_dim),
                    nn.Conv1d(hidden_dim, 5, kernel_size=1),
                    nn.LeakyReLU(),
                    nn.Conv1d(5, 1, kernel_size=1),
                    nn.Sigmoid()
                )
            )

    def forward(self, x):
        x = x.permute(0, 2, 1)

        attention_scores = []
        for mlp in self.mlp_blocks:
            score = mlp(x).squeeze(1)  # (batch_size, seq_len)
            attention_scores.append(score)

        attention_scores = torch.stack(attention_scores, dim=-1).mean(dim=-1)

        # weighted_sum = logsumexp_pooling(attention_scores)

        attention_weights = F.softmax(attention_scores, dim=1)
        weighted_sum = (attention_weights * attention_scores).sum(dim=1)

        return weighted_sum.squeeze(), attention_scores.squeeze()


class SelfGatedAttention(nn.Module):
    def __init__(self, hidden_dim):
        super(SelfGatedAttention, self).__init__()
        self.gate = nn.Sequential(
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        gate = self.gate(x)
        return x * gate


def logsumexp_pooling(scores, beta=5):
    # scores: (batch, seq_len)
    return (1.0 / beta) * torch.logsumexp(beta * scores, dim=1)

        
def compute_fix_avgpool_scaler(len_seq, kernel_size, padding_size):
    assert kernel_size == padding_size * 2 + 1
    return [kernel_size / (min(len_seq, min(kernel_size, padding_size + 1 + min(i, len_seq - i - 1))))
            for i in range(len_seq)]
            

class sliding_nn(nn.Module):
    def __init__(self, dim):
        super(sliding_nn, self).__init__()
        self.layer1 = nn.Linear(dim, 20)
        self.layer2 = nn.Linear(20, 5)
        self.layer3 = nn.Linear(5, 1)
        self.relu = nn.LeakyReLU()
        self.dropout = nn.Dropout(0.1)
        self.sigmoid = nn.Sigmoid()
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity='leaky_relu')
                nn.init.constant_(m.bias, 0)

    def slide_net(self, x, kernel_size, padding_size):
        seq_len, ker_siz, pad = x.shape[1], kernel_size, padding_size
        x = x.permute(0, 2, 1)
        x_meaned = F.avg_pool1d(x, ker_siz, padding=pad, stride=1)
        x_meaned = x_meaned.permute(0, 2, 1)
        scaler_ = compute_fix_avgpool_scaler(seq_len, kernel_size, padding_size)
        scaler_ = torch.tensor([scaler_], device=x_meaned.device).unsqueeze(-1)
        x_meaned = scaler_ * x_meaned
        x_1 = self.layer1(x_meaned)
        x_1 = self.relu(x_1)
        x_2 = self.layer2(x_1)
        x_3 = self.layer3(x_2)
        x_out = self.sigmoid(x_3)
        x_out_max, _ = torch.max(x_out, dim=1, keepdim=True)
        return x_out_max.squeeze(), x_out.squeeze()

    def forward(self, x):
        x1, _ = self.slide_net(x, 129, 64)
        x2, _ = self.slide_net(x, 257, 128)
        x3, _ = self.slide_net(x, 513, 256)
        return (x1 + x2 + x3) / 3

    def get_window_score(self, x, kernel_size=65):
        padding = kernel_size // 2
        _, window_score = self.slide_net(x, kernel_size, padding)
        return window_score.squeeze().detach().numpy()

import json
import math

import torch
from attrdict import AttrDict
from torch import nn
import torch.nn.functional as F

DEFAULT_ATTRIBUTES = (
    'index',
    'uuid',
    'name',
    'timestamp',
    'memory.total',
    'memory.free',
    'memory.used',
    'utilization.gpu',
    'utilization.memory'
)


def get_config(file_path):
    config_file = file_path  # "./weights/bert_config.json"
    json_file = open(config_file, 'r')
    json_object = json.load(json_file)
    config = AttrDict(json_object)
    return config


class BertLayerNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-12):
        super(BertLayerNorm, self).__init__()
        self.gamma = nn.Parameter(torch.ones(hidden_size))  # weight
        self.beta = nn.Parameter(torch.zeros(hidden_size))  # bias
        self.variance_epsilon = eps

    def forward(self, x):
        u = x.mean(-1, keepdim=True)
        s = (x - u).pow(2).mean(-1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.variance_epsilon)
        return self.gamma * x + self.beta


class BertEmbeddings(nn.Module):
    def __init__(self, config):
        super(BertEmbeddings, self).__init__()
        self.word_embeddings = nn.Embedding(
            config.vocab_size + 1, config.hidden_size, padding_idx=0)
        # origin embeddings
        # self.position_embeddings = nn.Embedding(
        #     config.max_position_embeddings, config.hidden_size)
        # one-hot relative embeddings
        # self.position_embeddings = RelativePositionOneHot(
        #     config.max_position_embeddings, config.hidden_size)
        # nn relative embeddings
        # self.position_embeddings = RelativePositionEmbedding(
        #     config.max_position_embeddings, config.hidden_size)
        # self.token_type_embeddings = nn.Embedding(
        #     config.type_vocab_size, config.hidden_size)
        self.LayerNorm = BertLayerNorm(config.hidden_size, eps=1e-12)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)

    def forward(self, input_ids, token_type_ids=None):
        words_embeddings = self.word_embeddings(input_ids)

        # if token_type_ids is None:
        #     token_type_ids = torch.zeros_like(input_ids)
        # token_type_embeddings = self.token_type_embeddings(token_type_ids)
        #
        # seq_length = input_ids.size(1)
        # position_ids = torch.arange(
        #     seq_length, dtype=torch.long, device=input_ids.device)
        # position_ids = position_ids.unsqueeze(0).expand_as(input_ids)
        # position_embeddings = self.position_embeddings(position_ids)

        # embeddings = words_embeddings + position_embeddings + token_type_embeddings
        embeddings = words_embeddings

        embeddings = self.LayerNorm(embeddings)
        embeddings = self.dropout(embeddings)

        return embeddings


# one-hot relative embeddings
class RelativePositionOneHot(nn.Module):
    def __init__(self, max_position_embeddings, embedding_dim):
        super(RelativePositionOneHot, self).__init__()
        self.max_position_embeddings = max_position_embeddings
        self.embedding_dim = embedding_dim

        self.position_embeddings = nn.Embedding(max_position_embeddings, embedding_dim)

        custom_weights = torch.zeros(max_position_embeddings, embedding_dim)
        for i in range(max_position_embeddings):
            custom_weights[i, i] = 1

        self.position_embeddings.weight = nn.Parameter(custom_weights, requires_grad=False)

    def forward(self, input_ids):
        """
        input_ids: tensor of shape (batch_size, seq_length)
        """
        position_ids = input_ids % self.max_position_embeddings

        position_embeddings = self.position_embeddings(position_ids)
        return position_embeddings


# nn relative embeddings
class RelativePositionEmbedding(nn.Module):
    def __init__(self, max_position_embeddings, hidden_size):
        super(RelativePositionEmbedding, self).__init__()
        self.position_embeddings = nn.Embedding(max_position_embeddings, hidden_size)
        self.relative = hidden_size

    def forward(self, input_ids):
        seq_length = input_ids.size(1)

        position_ids = torch.arange(seq_length, dtype=torch.long, device=input_ids.device) % self.relative
        position_ids = position_ids.unsqueeze(0).expand_as(input_ids)

        position_embeddings = self.position_embeddings(position_ids)

        return position_embeddings


class BertLayer(nn.Module):
    def __init__(self, config):
        super(BertLayer, self).__init__()

        self.attention = FlashBertAttention(config)

        self.intermediate = BertIntermediate(config)

        self.output = BertOutput(config)

    def forward(self, hidden_states, attention_mask, attention_show_flg=False):
        if attention_show_flg:
            attention_output, attention_probs = self.attention(
                hidden_states, attention_mask, attention_show_flg)
            intermediate_output = self.intermediate(attention_output)
            layer_output = self.output(intermediate_output, attention_output)
            return layer_output, attention_probs

        elif not attention_show_flg:
            attention_output = self.attention(
                hidden_states, attention_mask, attention_show_flg)
            intermediate_output = self.intermediate(attention_output)
            layer_output = self.output(intermediate_output, attention_output)
            return layer_output  # [batch_size, seq_length, hidden_size]


# self-attention
class BertAttention(nn.Module):
    def __init__(self, config):
        super(BertAttention, self).__init__()
        self.selfattn = BertSelfAttention(config)
        self.output = BertSelfOutput(config)

    def forward(self, input_tensor, attention_mask, attention_show_flg=False):
        if attention_show_flg:
            self_output, attention_probs = self.selfattn(
                input_tensor, attention_mask, attention_show_flg)
            attention_output = self.output(self_output, input_tensor)
            return attention_output, attention_probs

        elif not attention_show_flg:
            self_output = self.selfattn(
                input_tensor, attention_mask, attention_show_flg)
            attention_output = self.output(self_output, input_tensor)
            return attention_output


class BertSelfAttention(nn.Module):
    def __init__(self, config):
        super(BertSelfAttention, self).__init__()

        self.num_attention_heads = config.num_attention_heads
        self.attention_head_size = int(config.hidden_size / config.num_attention_heads)
        self.all_head_size = self.num_attention_heads * self.attention_head_size

        self.query = nn.Linear(config.hidden_size, self.all_head_size)
        self.key = nn.Linear(config.hidden_size, self.all_head_size)
        self.value = nn.Linear(config.hidden_size, self.all_head_size)

        self.dropout = nn.Dropout(config.attention_probs_dropout_prob)

    def transpose_for_scores(self, x):
        new_x_shape = x.size()[:-1] + (self.num_attention_heads, self.attention_head_size)
        x = x.view(*new_x_shape)
        return x.permute(0, 2, 1, 3)

    def forward(self, hidden_states, attention_mask, attention_show_flg=False):
        mixed_query_layer = self.query(hidden_states)
        mixed_key_layer = self.key(hidden_states)
        mixed_value_layer = self.value(hidden_states)

        query_layer = self.transpose_for_scores(mixed_query_layer)
        key_layer = self.transpose_for_scores(mixed_key_layer)
        value_layer = self.transpose_for_scores(mixed_value_layer)
        attention_scores = torch.matmul(
            query_layer, key_layer.transpose(-1, -2))
        attention_scores = attention_scores / math.sqrt(self.attention_head_size)

        attention_scores = attention_scores + attention_mask

        attention_probs = nn.Softmax(dim=-1)(attention_scores)

        attention_probs = self.dropout(attention_probs)

        context_layer = torch.matmul(attention_probs, value_layer)
        context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
        new_context_layer_shape = context_layer.size()[:-2] + (self.all_head_size,)
        context_layer = context_layer.view(*new_context_layer_shape)

        if attention_show_flg:
            return context_layer, attention_probs
        elif not attention_show_flg:
            return context_layer


# flash attention
class FlashBertAttention(nn.Module):
    def __init__(self, config):
        super(FlashBertAttention, self).__init__()
        self.selfattn = FlashBertSelfAttention(config)
        self.output = BertSelfOutput(config)

    def forward(self, input_tensor, attention_mask, attention_show_flg=False):
        if attention_show_flg:
            self_output, attention_probs = self.selfattn(input_tensor, attention_mask, attention_show_flg)
            attention_output = self.output(self_output, input_tensor)
            return attention_output, attention_probs

        elif not attention_show_flg:
            self_output = self.selfattn(input_tensor, attention_mask, attention_show_flg)
            attention_output = self.output(self_output, input_tensor)
            return attention_output


class FlashBertSelfAttention(nn.Module):
    def __init__(self, config):
        super(FlashBertSelfAttention, self).__init__()

        self.num_attention_heads = config.num_attention_heads
        self.attention_head_size = int(config.hidden_size / config.num_attention_heads)
        self.all_head_size = self.num_attention_heads * self.attention_head_size

        self.query = nn.Linear(config.hidden_size, self.all_head_size)
        self.key = nn.Linear(config.hidden_size, self.all_head_size)
        self.value = nn.Linear(config.hidden_size, self.all_head_size)

        self.dropout = nn.Dropout(config.attention_probs_dropout_prob)

        # AliBi attenuation coefficient
        self.scale = self.attention_head_size ** -0.5
        slopes = torch.pow(2.0, torch.arange(0, self.num_attention_heads) / self.num_attention_heads)
        self.register_buffer("slopes", slopes)

    def transpose_for_scores(self, x):
        new_x_shape = x.size()[:-1] + (self.num_attention_heads, self.attention_head_size)
        x = x.view(*new_x_shape)
        return x.permute(0, 2, 1, 3)

    def forward(self, hidden_states, attention_mask, attention_show_flg=False):
        mixed_query_layer = self.query(hidden_states)
        mixed_key_layer = self.key(hidden_states)
        mixed_value_layer = self.value(hidden_states)

        query_layer = self.transpose_for_scores(mixed_query_layer)
        key_layer = self.transpose_for_scores(mixed_key_layer)
        value_layer = self.transpose_for_scores(mixed_value_layer)

        # attention_output, attention_probs = FlashAttention.apply(
        #     query_layer, key_layer, value_layer, attention_mask, dropout_p=self.dropout.p
        # )

        # attention_output = attention_output.permute(0, 2, 1, 3).contiguous()
        # new_context_layer_shape = attention_output.size()[:-2] + (self.all_head_size,)
        # attention_output = attention_output.view(*new_context_layer_shape)

        # flash-selfattention
        # dk = self.attention_head_size
        # attention_scores = torch.matmul(query_layer, key_layer.transpose(-1, -2)) / math.sqrt(dk)
        #
        # attention_scores += attention_mask
        #
        # attention_scores = attention_scores - attention_scores.max(dim=-1, keepdim=True).values
        #
        # attention_probs = torch.softmax(attention_scores, dim=-1)
        # attention_probs = self.dropout(attention_probs)

        attention_scores = torch.matmul(query_layer, key_layer.transpose(-1, -2)) * self.scale

        position_bias = self._generate_alibi_bias(query_layer.size(2), query_layer.device)
        attention_scores += position_bias

        attention_scores += attention_mask

        attention_scores = attention_scores - attention_scores.max(dim=-1, keepdim=True).values

        attention_probs = torch.softmax(attention_scores, dim=-1)
        attention_probs = self.dropout(attention_probs)

        context_layer = torch.matmul(attention_probs, value_layer)
        context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
        new_context_shape = context_layer.size()[:-2] + (self.all_head_size,)
        context_layer = context_layer.view(*new_context_shape)

        if attention_show_flg:
            return context_layer, attention_probs
        elif not attention_show_flg:
            return context_layer

    def _generate_alibi_bias(self, seq_len, device):
        position_ids = torch.arange(seq_len, device=device).unsqueeze(0)
        relative_positions = (position_ids - position_ids.transpose(0, 1)).abs()

        slopes = self.slopes.view(-1, 1, 1)  # (num_heads, 1, 1)
        bias = -slopes * relative_positions
        return bias  # (num_heads, seq_len, seq_len)


class BertSelfOutput(nn.Module):
    def __init__(self, config):
        super(BertSelfOutput, self).__init__()

        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.LayerNorm = BertLayerNorm(config.hidden_size, eps=1e-12)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)

    def forward(self, hidden_states, input_tensor):
        hidden_states = self.dense(hidden_states)
        hidden_states = self.dropout(hidden_states)
        hidden_states = self.LayerNorm(hidden_states + input_tensor)
        return hidden_states


def gelu(x):
    return x * 0.5 * (1.0 + torch.erf(x / math.sqrt(2.0)))


def geglu(x):
    elu_out = F.elu(x)
    gate_out = torch.sigmoid(x)
    return elu_out * gate_out


class BertIntermediate(nn.Module):
    def __init__(self, config):
        super(BertIntermediate, self).__init__()

        self.dense = nn.Linear(config.hidden_size, config.intermediate_size)

        self.intermediate_act_fn = geglu

    def forward(self, hidden_states):
        hidden_states = self.dense(hidden_states)
        hidden_states = self.intermediate_act_fn(hidden_states)
        return hidden_states


class BertOutput(nn.Module):
    def __init__(self, config):
        super(BertOutput, self).__init__()

        self.dense = nn.Linear(config.intermediate_size, config.hidden_size)

        self.LayerNorm = BertLayerNorm(config.hidden_size, eps=1e-12)

        self.dropout = nn.Dropout(config.hidden_dropout_prob)

    def forward(self, hidden_states, input_tensor):
        hidden_states = self.dense(hidden_states)
        hidden_states = self.dropout(hidden_states)
        hidden_states = self.LayerNorm(hidden_states + input_tensor)
        return hidden_states


class BertEncoder(nn.Module):
    def __init__(self, config):
        super(BertEncoder, self).__init__()
        self.layer = nn.ModuleList([BertLayer(config)
                                    for _ in range(config.num_hidden_layers)])
        # self.layer = nn.ModuleList([nn.Linear(config.hidden_size, config.hidden_size)
        #                             for _ in range(config.num_hidden_layers)])                            

    def forward(self, hidden_states, attention_mask, output_all_encoded_layers=True, attention_show_flg=False):
        all_encoder_layers = []
        for i, layer_module in enumerate(self.layer):
            if attention_show_flg:
                hidden_states, attention_probs = layer_module(
                    hidden_states, attention_mask, attention_show_flg)
            elif not attention_show_flg:
                hidden_states = layer_module(
                    hidden_states, attention_mask, attention_show_flg)
            if output_all_encoded_layers:
                all_encoder_layers.append(hidden_states)

        if not output_all_encoded_layers:
            all_encoder_layers.append(hidden_states)

        if attention_show_flg:
            return all_encoder_layers, attention_probs
        elif not attention_show_flg:
            return all_encoder_layers


class BertPooler(nn.Module):
    def __init__(self, config):
        super(BertPooler, self).__init__()

        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.activation = nn.Tanh()

    def forward(self, hidden_states):
        first_token_tensor = hidden_states[:, 0]

        pooled_output = self.dense(first_token_tensor)

        pooled_output = self.activation(pooled_output)

        return pooled_output


class BertModel(nn.Module):
    def __init__(self, config):
        super(BertModel, self).__init__()

        self.embeddings = BertEmbeddings(config)
        self.encoder = BertEncoder(config)
        self.pooler = BertPooler(config)

    def forward(self, input_ids, token_type_ids=None, attention_mask=None, output_all_encoded_layers=True,
                attention_show_flg=False):
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        if token_type_ids is None:
            token_type_ids = torch.zeros_like(input_ids)

        extended_attention_mask = attention_mask.unsqueeze(1).unsqueeze(2)

        extended_attention_mask = extended_attention_mask.to(
            dtype=torch.float32)
        extended_attention_mask = (1.0 - extended_attention_mask) * -10000.0

        embedding_output = self.embeddings(input_ids, token_type_ids)

        if attention_show_flg:
            encoded_layers, attention_probs = self.encoder(embedding_output,
                                                           extended_attention_mask,
                                                           output_all_encoded_layers, attention_show_flg)

        elif not attention_show_flg:
            encoded_layers = self.encoder(embedding_output,
                                          extended_attention_mask,
                                          output_all_encoded_layers, attention_show_flg)

        pooled_output = self.pooler(encoded_layers[-1])

        if not output_all_encoded_layers:
            encoded_layers = encoded_layers[-1]

        if attention_show_flg:
            return encoded_layers, pooled_output, attention_probs
        elif not attention_show_flg:
            return encoded_layers, pooled_output


class BertPreTrainingHeads(nn.Module):
    def __init__(self, config):
        super(BertPreTrainingHeads, self).__init__()

        config.vocab_size = config.ss_size
        self.predictions = MaskedWordPredictions(config)
        self.seq_relationship = SeqRelationship(config, 2)

    def forward(self, sequence_output, pooled_output):
        prediction_scores = self.predictions(sequence_output)
        seq_relationship_score = self.seq_relationship(pooled_output)

        return prediction_scores, seq_relationship_score


class MaskedWordPredictions(nn.Module):
    def __init__(self, config):
        super(MaskedWordPredictions, self).__init__()

        self.transform = BertPredictionHeadTransform(config)

        self.decoder = nn.Linear(in_features=config.hidden_size,
                                 out_features=config.vocab_size,
                                 bias=False)
        self.bias = nn.Parameter(torch.zeros(
            config.vocab_size))

    def forward(self, hidden_states):
        hidden_states = self.transform(hidden_states)
        hidden_states = self.decoder(hidden_states) + self.bias

        return hidden_states


class BertPredictionHeadTransform(nn.Module):
    def __init__(self, config):
        super(BertPredictionHeadTransform, self).__init__()

        self.dense = nn.Linear(config.hidden_size, config.hidden_size)

        self.transform_act_fn = geglu

        self.LayerNorm = BertLayerNorm(config.hidden_size, eps=1e-12)

    def forward(self, hidden_states):
        hidden_states = self.dense(hidden_states)
        # hidden_states = self.transform_act_fn(hidden_states)
        hidden_states = self.LayerNorm(hidden_states)
        return hidden_states


class SeqRelationship(nn.Module):
    def __init__(self, config, out_features=2):
        super(SeqRelationship, self).__init__()

        self.seq_relationship = nn.Linear(config.hidden_size, out_features)

    def forward(self, pooled_output):
        return self.seq_relationship(pooled_output)


class BertForPreTraining(nn.Module):
    def __init__(self, config, net_bert):
        super(BertForPreTraining, self).__init__()

        self.bert = net_bert

        self.pretraining_tasks = BertPreTrainingHeads(config)

    def forward(self, input_ids, is_train=False, token_type_ids=None, attention_mask=None, attention_show_flg=False):
        if not attention_show_flg:
            encoded_layers, pooled_output = self.bert(
                input_ids, token_type_ids, attention_mask, output_all_encoded_layers=False, attention_show_flg=False)

        else:
            encoded_layers, pooled_output, attention_probs = self.bert(
                input_ids, token_type_ids, attention_mask, output_all_encoded_layers=False, attention_show_flg=True)

        if is_train:
            pooled_output_0, pooled_output_1 = torch.chunk(pooled_output, 2, dim=0)
            stacked = torch.stack((pooled_output_0, pooled_output_1), dim=0)  # shape: (2, n, d)
            pooled_output = torch.mean(stacked, dim=0)  # shape: (n, d)

        prediction_scores, seq_relationship_score = self.pretraining_tasks(encoded_layers, pooled_output)
        return prediction_scores, seq_relationship_score, encoded_layers

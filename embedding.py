import torch
from dataset import Dataset

class Embedding(torch.nn.Module):

    def __init__(self, vocab_size, embedding_dim=20):
        super().__init__()

        self.weight = torch.nn.Parameter(torch.randn(vocab_size, embedding_dim))

        def forward(self, x):
            return self.weights[x]

dataset = Dataset()

x, y = next(dataset.get_batch())

vocab_size = len(dataset.encoder.vocab)

embedding = Embedding(vocab_size, embedding_dim = 64)

output = embedding(x)

print("Input shape:", x.shape)
print("Weight shape:", embedding.weights.shape)
print("Output shape:", output.shape)
print("Parameters:", embedding.weights.numel())

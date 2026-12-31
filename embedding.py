import torch
from dataset import Dataset


class Embedding(torch.nn.Module):

    def __init__(self, vocab_size, embedding_dim=64):
        super().__init__()

        self.weight = torch.nn.Parameter(
            torch.randn(vocab_size, embedding_dim) * 0.02
        )

    def forward(self, x):
        return self.weight[x]


class PositionalEmbedding(torch.nn.Module):

    def __init__(self, context_length, embedding_dim):
        super().__init__()

        self.weight = torch.nn.Parameter(
            torch.randn(context_length, embedding_dim) * 0.02
        )

    def forward(self, x):
        T = x.shape[1]

        positions = torch.arange(T, device=x.device)

        return self.weight[positions]


class CombinedEmbedding(torch.nn.Module):

    def __init__(self, vocab_size, context_length, embedding_dim):
        super().__init__()

        self.token_embedding = Embedding(
            vocab_size, embedding_dim
        )

        self.position_embedding = PositionalEmbedding(
            context_length, embedding_dim
        )

    def forward(self, x):
        token_vectors = self.token_embedding(x)
        position_vectors = self.position_embedding(x)

        return token_vectors + position_vectors


if __name__ == "__main__":

    torch.manual_seed(42)

    # Device configuration
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Hyperparameters
    embedding_dim = 64
    learning_rate = 0.01

    # Load dataset
    dataset = Dataset()

    x, y = next(dataset.get_batch())

    x = x.to(device)
    y = y.to(device)

    vocab_size = len(dataset.encoder.vocab)
    context_length = dataset.context_window

    # Initialize combined embedding layer
    embedding = CombinedEmbedding(
        vocab_size=vocab_size,
        context_length=context_length,
        embedding_dim=embedding_dim
    ).to(device)

    # Forward pass
    output = embedding(x)

    print("Device:", device)
    print("Input tokens:", x)
    print("Input shape:", x.shape)

    print(
        "Token weight shape:",
        embedding.token_embedding.weight.shape
    )

    print(
        "Position weight shape:",
        embedding.position_embedding.weight.shape
    )

    print("Combined output shape:", output.shape)

    print(
        "Total parameters:",
        sum(p.numel() for p in embedding.parameters())
    )

    # Select a token and position for observation
    token_id = x[0, 0].item()
    position_id = 0

    # Save original weights
    token_before = (
        embedding.token_embedding.weight[token_id]
        .detach().clone()
    )

    position_before = (
        embedding.position_embedding.weight[position_id]
        .detach().clone()
    )

    print("\nToken ID:", token_id)

    print("Token before:", token_before[:5])
    print("Position before:", position_before[:5])

    # Temporary loss for testing
    loss = (output ** 2).sum()

    print("\nLoss before update:", loss.item())

    # Clear gradients
    embedding.zero_grad()

    # Backpropagation
    loss.backward()

    # Inspect gradients
    print(
        "\nToken gradient:",
        embedding.token_embedding.weight.grad[token_id][:5]
    )

    print(
        "Position gradient:",
        embedding.position_embedding.weight.grad[position_id][:5]
    )

    # Manual gradient descent for all trainable parameters
    with torch.no_grad():
        for parameter in embedding.parameters():
            if parameter.grad is not None:
                parameter -= learning_rate * parameter.grad

    # Observe updated weights
    token_after = (
        embedding.token_embedding.weight[token_id]
        .detach().clone()
    )

    position_after = (
        embedding.position_embedding.weight[position_id]
        .detach().clone()
    )

    print("\nToken after:", token_after[:5])
    print("Position after:", position_after[:5])

    print("\nToken change:", (token_after - token_before)[:5])

    print(
        "Position change:",
        (position_after - position_before)[:5]
    )

    # Recalculate loss
    with torch.no_grad():
        new_output = embedding(x)
        new_loss = (new_output ** 2).sum()

    print("\nLoss after update:", new_loss.item())
    print("Loss reduced:", new_loss.item() < loss.item())

    embedding.zero_grad()
import pickle

class TokenEncoder:
    def __init__(self, state_path="./tokenizer_state.pkl"):
        with open(state_path, "rb") as f:
            self.tokenizer_state = pickle.load(f)

    def tokenize(self, text):
        for char in text:
            yield self.tokenizer_state.vocab[char]


if __name__ == "__main__":
    encoder = TokenEncoder()
    text = "Hello, world!"
    tokens = list(encoder.tokenize(text))
    print("Tokenized output:", tokens)
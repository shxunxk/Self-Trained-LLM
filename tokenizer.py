import pickle

class TokenEncoder:
    def __init__(self, state_path="./tokenizer_state.pkl"):
        with open(state_path, "rb") as f:
            self.tokenizer_state = pickle.load(f)
        self.vocab = self.tokenizer_state["vocab"]
        self.reverse_vocab = {v: k for k, v in self.vocab.items()}


    def encode_text(self, text):
        return list(text.encode('utf-8'))

    def decode_text(self, byte_tokens):
        return bytes(byte_tokens).decode('utf-8', errors='ignore')

    def tokenize(self, byte_tokens):
        max_len = max(map(len, self.reverse_vocab))
        i = 0
        while i < len(byte_tokens):
            for length in range(max_len, 0, -1):

                if i + length > len(byte_tokens):
                    continue

                chunk = bytes(byte_tokens[i:i + length])

                if chunk in self.reverse_vocab:
                    yield self.reverse_vocab[chunk]
                    i += length
                    break


    def detokenize(self, token_ids):
        byte_tokens = []
        for token_id in token_ids:
            if token_id in self.vocab:
                byte_tokens.extend(self.vocab[token_id])
            else:
                raise ValueError(f"Token ID {token_id} not found in vocabulary.")
        return self.decode_text(byte_tokens)




if __name__ == "__main__":
    encoder = TokenEncoder()
    with open("train.txt", "r", encoding="utf-8") as f:
        text = f.read()

    tokenized = list(encoder.tokenize(encoder.encode_text(text)))
    detokenized = encoder.detokenize(tokenized)

    print("Lossless:", text == detokenized)

    compression = (1 - len(tokenized) / len(encoder.encode_text(text))) * 100
    print(f"Compression: {compression:.2f}%")
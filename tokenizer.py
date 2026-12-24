import os

class BPETokentizer():

    def __init__(self):
        self.vocab = {i: bytes([i]) for i in range(256)}
        self.merges = {}

    def encoder(self, text):
        return list(text.encode('utf-8'))

    def get_stats(self, tokens):
        counts = {}

        for pair in zip(tokens, tokens[1:]):
            counts[pair] = counts.get(pair, 0) + 1

        return counts
    

if __name__ == "__main__":
    tokenizer = BPETokentizer()
    text = "Hello, world!"
    encoded = tokenizer.encoder(text)
    stats = tokenizer.get_stats(encoded)

    best_pair = max(stats, key=stats.get)
    new_id = len(tokenizer.vocab)
    tokenizer.merges[best_pair] = new_id
    tokenizer.vocab[new_id] = ( tokenizer.vocab[best_pair[0]] + tokenizer.vocab[best_pair[1]])

    print("Encoded tokens:", encoded, tokenizer.merges)
    print("Token pair frequencies:", stats)
    print("Most frequent token pair:", max(stats, key=stats.get))

    os.save("./tokenizer_state.pt", tokenizer)
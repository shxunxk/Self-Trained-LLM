import pickle

class BPETokentizer():

    def __init__(self):
        self.vocab = {i: bytes([i]) for i in range(256)}
        self.merges = {}

    def encoder(self, text):
        return list(text.encode('utf-8'))

    def combine(self, text, iter=500):
        tokens = self.encoder(text)
        for _ in range(iter):
            counts = {}
            for pair in zip(tokens, tokens[1:]):
                counts[pair] = counts.get(pair, 0) + 1
            if not counts:
                break
            best_pair = max(counts, key=counts.get)
            if counts[best_pair] < 2:
                break
            new_id = len(self.vocab)
            self.merges[best_pair] = new_id
            self.vocab[new_id] = (self.vocab[best_pair[0]] + self.vocab[best_pair[1]])
            
            i = 0
            while i < len(tokens) - 1:
                if tokens[i] == best_pair[0] and tokens[i + 1] == best_pair[1]:
                    tokens[i] = new_id
                    del tokens[i + 1]
                i += 1
            print(
                f"Merge {_ + 1} | "
                f"Pair: {best_pair} | "
                f"Frequency: {counts[best_pair]} | "
                f"New ID: {new_id} | "
                f"Token: {self.vocab[new_id]} | "
                f"Length: {len(tokens)}"
            )
    

if __name__ == "__main__":
    tokenizer = BPETokentizer()

    with open("bpe.txt", "r", encoding="utf-8") as f:
        text = f.read()
        
    tokenizer.combine(text)

    print("Encoded tokens:", tokenizer.vocab, tokenizer.merges)

    with open("tokenizer_state.pkl", "wb") as f:
        pickle.dump({
            "vocab": tokenizer.vocab,
            "merges": tokenizer.merges
        }, f)
from tokenizer import TokenEncoder
import torch

class Dataset:
    
    def __init__(self):
        with open('./train.txt', 'r', encoding='utf-8') as f:
            self.train = f.read()

        self.encoder = TokenEncoder()

        self.context_window = 8
        self.batch_size = 2
        self.tokens_list = None
        self.batches = 100

    def token_split(self):
        return self.encoder.tokenize(self.encoder.encode_text(self.train))

    def token_prepare(self, cw = 8):
        self.context_window = cw
        self.tokens_list = list(self.token_split())
        with open('./x.txt', 'w', encoding='utf-8') as f:
            i = 0
            while i < len(self.tokens_list):
                x = self.tokens_list[i:i+self.context_window]
                y = self.tokens_list[i+1:i+self.context_window+1]

                print(f'X {i}/{len(self.tokens_list)}: {x} | Y: {y}')
                f.write(f'{x}: {y}\n')

                if(i + self.context_window + 8 >= len(self.tokens_list)):
                    break

                i += self.context_window

    def get_batch(self):

        self.tokens_list = torch.tensor(list(self.token_split()), dtype=torch.long)

        for _ in range(self.batches):

            ind = torch.randint(
                0,
                len(self.tokens_list) - self.context_window,
                (self.batch_size,)
            )

            x = torch.stack([
                self.tokens_list[i:i+self.context_window]
                for i in ind
            ])

            y = torch.stack([
                self.tokens_list[i+1:i+self.context_window+1]
                for i in ind
            ])

            yield x, y



if __name__ == '__main__':
    dataset = Dataset()
    # dataset.token_prepare(cw=8)
    x_batches, y_batches = zip(*dataset.get_batch())
    x = torch.stack(x_batches)
    y = torch.stack(y_batches)
    print(x.shape, y.shape)
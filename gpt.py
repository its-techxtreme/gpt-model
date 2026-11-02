class Vocab:
    def __init__(self):
        self.itos = []
        self.stoi = {}

    def fit(self, text):
        if not isinstance(text, str):
            raise TypeError("text has to be a string")
        chars = sorted(set(text))
        self.itos = chars
        self.stoi = {c: i for i, c in enumerate(chars)}
        return len(self.itos)

    def encode(self, text):
        if not isinstance(text, str):
            raise TypeError("text has to be a string")
        if text and not self.itos:
            raise ValueError("vocab is empty")
        out = []
        for c in text:
            try:
                out.append(self.stoi[c])
            except KeyError:
                raise ValueError("char not in vocab: %r" % c) from None
        return out

    def decode(self, ids):
        out = []
        n = len(self.itos)
        for i in ids:
            # bool is an int and we dont want True sneaking in as id 1
            if isinstance(i, bool) or not isinstance(i, int):
                raise TypeError("ids have to be ints")
            if i < 0 or i >= n:
                raise ValueError("id out of range")
            out.append(self.itos[i])
        return "".join(out)

    def __len__(self):
        return len(self.itos)

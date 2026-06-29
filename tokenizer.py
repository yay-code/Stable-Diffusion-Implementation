import json
import regex


class tokenizer:

    def __init__(self, vocab_path, merges_path):
        with open(vocab_path, "r", encoding="utf-8") as f:
            self.encoder = json.load(f)
        self.decoder = {v: k for k, v in self.encoder.items()}

        with open(merges_path, "r", encoding="utf-8") as f:
            lines = f.read().strip().split("\n")
            lines = lines[1:]
        self.bpe_merges = [tuple(line.split()) for line in lines]
        self.bpe_ranks = {pair: i for i, pair in enumerate(self.bpe_merges)}

        self.byte_encoder = self._bytes_to_unicode()
        self.byte_decoder = {v: k for k, v in self.byte_encoder.items()}

        self.pat = regex.compile(
            r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""",
            regex.IGNORECASE,
        )

        self.start_of_text = self.encoder.get("<|startoftext|>", 49406)
        self.end_of_text = self.encoder.get("<|endoftext|>", 49407)
        self.pad_token = self.start_of_text

    def _bytes_to_unicode(self):
        bs = list(range(ord("!"), ord("~") + 1))
        bs += list(range(ord("¡"), ord("¬") + 1))
        bs += list(range(ord("®"), ord("ÿ") + 1))
        cs = bs[:]
        n = 0
        for b in range(2 ** 8):
            if b not in bs:
                bs.append(b)
                cs.append(2 ** 8 + n)
                n += 1
        cs = [chr(c) for c in cs]
        return dict(zip(bs, cs))

    def _get_pairs(self, word):
        pairs = set()
        prev_char = word[0]
        for char in word[1:]:
            pairs.add((prev_char, char))
            prev_char = char
        return pairs

    def _bpe(self, token):
        word = tuple(token)
        pairs = self._get_pairs(word)
        if not pairs:
            return token

        while True:
            bigram = min(pairs, key=lambda pair: self.bpe_ranks.get(pair, float("inf")))
            if bigram not in self.bpe_ranks:
                break
            first, second = bigram
            new_word = []
            i = 0
            while i < len(word):
                try:
                    j = word.index(first, i)
                    new_word.extend(word[i:j])
                    i = j
                except ValueError:
                    new_word.extend(word[i:])
                    break
                if word[i] == first and i < len(word) - 1 and word[i + 1] == second:
                    new_word.append(first + second)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = tuple(new_word)
            if len(word) == 1:
                break
            pairs = self._get_pairs(word)
        return " ".join(word)

    def encode(self, text, max_length=77):
        text = text.lower().strip()
        bpe_tokens = []
        for match in regex.findall(self.pat, text):
            encoded = "".join(self.byte_encoder[b] for b in match.encode("utf-8"))
            bpe_result = self._bpe(encoded)
            for bpe_token in bpe_result.split(" "):
                if bpe_token in self.encoder:
                    bpe_tokens.append(self.encoder[bpe_token])

        tokens = [self.start_of_text] + bpe_tokens[:max_length - 2] + [self.end_of_text]

        while len(tokens) < max_length:
            tokens.append(self.pad_token)

        return tokens

    def decode(self, tokens):
        tokens = [t for t in tokens if t != self.pad_token and t != self.start_of_text and t != self.end_of_text]
        text = "".join(self.decoder.get(t, "") for t in tokens)
        text = bytearray([self.byte_decoder[c] for c in text if c in self.byte_decoder]).decode("utf-8", errors="replace")
        return text

# -*- coding: utf-8 -*
"""
Vocabulary: token ↔ id mapping loaded from a vocab file.
"""
import collections
from utils.utils import convert_to_unicode


class Vocabulary(object):
    """Vocabulary"""

    def __init__(self, vocab_path, unk_token):
        """
        :param vocab_path: path to the vocabulary file (required)
        :param unk_token:  token string used for unknown words (required)
        """
        if not vocab_path:
            raise ValueError("vocab_path can't be None")

        self.vocab_path = vocab_path
        self.unk_token = unk_token
        self.vocab_dict, self.id_dict = self.load_vocab()
        self.vocab_size = len(self.id_dict)

    def load_vocab(self):
        """
        Load vocab from file and return (token→id, id→token) dicts.
        """
        vocab_dict = collections.OrderedDict()
        id_dict = collections.OrderedDict()
        file_vocab = open(self.vocab_path, encoding='utf-8')
        for num, line in enumerate(file_vocab):
            items = convert_to_unicode(line.strip()).split("\t")
            if len(items) > 2:
                break
            token = items[0]
            if len(items) == 2:
                index = items[1]
            else:
                index = num
            token = token.strip()

            vocab_dict[token] = int(index)
            id_dict[index] = token

        return vocab_dict, id_dict

    def add_reserve_id(self):
        """Reserve special ids (placeholder for future use)."""
        pass

    def convert_tokens_to_ids(self, tokens):
        """
        :param tokens:
        :return:
        """
        output = []
        UNK = self.vocab_dict[self.unk_token]
        for item in tokens:
            output.append(self.vocab_dict.get(item, UNK))
        return output

    def convert_ids_to_tokens(self, ids):
        """
        :param ids:
        :return:
        """
        output = []
        for item in ids:
            output.append(self.id_dict.get(item, self.unk_token))
        return output

    def get_vocab_size(self):
        """Return the number of entries in the vocabulary."""
        return len(self.id_dict)

    def covert_id_to_token(self, id):
        """
        :param id:
        :return: token
        """
        return self.id_dict.get(id, self.unk_token)

    def covert_token_to_id(self, token):
        """
        :param token:
        :return: id
        """
        UNK = self.vocab_dict[self.unk_token]
        return self.vocab_dict.get(token, UNK)

    def __getitem__(self, key):
        if isinstance(key, int):
            if key in self.id_dict:
                return self.id_dict[key]
            else:
                return self.unk_token
        elif isinstance(key, str):
            if key in self.vocab_dict:
                return self.vocab_dict[key]
            else:
                return self.vocab_dict[self.unk_token]

        else:
            raise RuntimeError("data type of input key %s is not supported" %
                               (str(type(key))))
            return None


if __name__ == "__main__":
    test_vocab = Vocabulary("../../../bert_zh_base_v2/vocab.txt", "[UNK]")
    vocab_dict, id_dict = test_vocab.load_vocab()
    for item in vocab_dict:
        print(item, vocab_dict[item])

    print(test_vocab[item])

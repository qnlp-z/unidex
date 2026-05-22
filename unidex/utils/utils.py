# -*- coding: utf-8 -*
import os
import six
import json
import unicodedata


def get_query_text(vocab, input_ids):
    input_ids = input_ids.tolist()
    word_list = []
    for i in input_ids:
        if i == 2:
            break
        if i in [0, 1]:
            continue
        word_list.append(vocab.covert_id_to_token(str(int(i))))

    query = ''.join(word_list)
    return query


def truncation_words(words, max_seq_length, truncation_type="KEEP_HEAD"):
    """
    :param words:
    :param max_seq_length:
    :param truncation_type:
    :return:
    """

    assert truncation_type in [
        "KEEP_HEAD", "KEEP_TAIL", "KEEP_BOTH_HEAD_TAIL"
    ], "truncation_type should be in [KEEP_HEAD, KEEP_TAIL, KEEP_BOTH_HEAD_TAIL], but got %s" % truncation_type

    if len(words) > max_seq_length:
        if truncation_type == "KEEP_HEAD":
            words = words[0:max_seq_length]
        elif truncation_type == "KEEP_TAIL":
            tmp = words[0:max_seq_length - 1]
            tmp.append(words[-1])
            words = tmp
        elif truncation_type == "KEEP_BOTH_HEAD_TAIL":
            tmp = words[1:max_seq_length - 2]
            tmp.insert(0, words[0])
            tmp.insert(max_seq_length - 1, words[-1])
            words = tmp
    return words


def _truncate_seq_pair(tokens_a, tokens_b, max_length):
    """Truncates a sequence pair in place to the maximum length."""
    # This is a simple heuristic which will always truncate the longer sequence
    # one token at a time. This makes more sense than truncating an equal percent
    # of tokens from each, since if one sequence is very short then each token
    # that's truncated likely contains more information than a longer sequence.

    while True:
        total_length = len(tokens_a) + len(tokens_b)
        if total_length <= max_length:
            break
        if len(tokens_a) > len(tokens_b):
            tokens_a.pop()
        else:
            tokens_b.pop()


def truncate_seq_pair(tokens_a, tokens_b, max_length):
    """
    :param tokens_a:
    :param tokens_a:
    :param max_length:
    :return:
    """
    while True:
        total_length = len(tokens_a) + len(tokens_b)
        if total_length <= max_length:
            break
        if len(tokens_a) > len(tokens_b):
            tokens_a.pop()
        else:
            tokens_b.pop()


def convert_to_unicode(text):
    """Converts `text` to Unicode (if it's not already), assuming utf-8 input."""
    if six.PY3:
        if isinstance(text, str):
            return text
        elif isinstance(text, bytes):
            return text.decode("utf-8", "ignore")
        else:
            raise ValueError("Unsupported string type: %s" % (type(text)))
    elif six.PY2:
        if isinstance(text, str):
            return text.decode("utf-8", "ignore")
        elif isinstance(text, unicode):
            return text
        else:
            raise ValueError("Unsupported string type: %s" % (type(text)))
    else:
        raise ValueError("Not running on Python2 or Python 3?")


def whitespace_tokenize(text):
    """Runs basic whitespace cleaning and splitting on a peice of text."""
    text = text.strip()
    if not text:
        return []
    tokens = text.split()
    return tokens


def is_whitespace(char):
    """Checks whether `chars` is a whitespace character."""
    # \t, \n, and \r are technically contorl characters but we treat them
    # as whitespace since they are generally considered as such.
    if char == " " or char == "\t" or char == "\n" or char == "\r":
        return True
    cat = unicodedata.category(char)
    if cat == "Zs":
        return True
    return False


def is_control(char):
    """Checks whether `chars` is a control character."""
    # These are technically control characters but we count them as whitespace
    # characters.
    if char == "\t" or char == "\n" or char == "\r":
        return False
    cat = unicodedata.category(char)
    if cat.startswith("C"):
        return True
    return False


def is_punctuation(char):
    """Checks whether `chars` is a punctuation character."""
    cp = ord(char)
    # We treat all non-letter/number ASCII as punctuation.
    # Characters such as "^", "$", and "`" are not in the Unicode
    # Punctuation class but we treat them as punctuation anyways, for
    # consistency.
    if ((cp >= 33 and cp <= 47) or (cp >= 58 and cp <= 64) or
        (cp >= 91 and cp <= 96) or (cp >= 123 and cp <= 126)):
        return True
    cat = unicodedata.category(char)
    if cat.startswith("P"):
        return True
    return False


def clean_text(text):
    """Performs invalid character removal and whitespace cleanup on text."""
    output = []
    for char in text:
        cp = ord(char)
        if cp == 0 or cp == 0xfffd or is_control(char):
            continue
        if is_whitespace(char):
            output.append(" ")
        else:
            output.append(char)
    return "".join(output)


# This is typically used for generation tasks where examples are sampled by length
# (bucketing) to reduce padding within each batch.
def interleave_keys(a, b):
    """Interleave bits from two sort keys to form a joint sort key.
    Examples that are similar in both of the provided keys will have similar
    values for the key defined by this function. Useful for tasks with two
    text fields like machine translation or natural language inference.
    """

    def interleave(args):
        return ''.join([x for t in zip(*args) for x in t])

    return int(''.join(interleave(format(x, '016b') for x in (a, b))), base=2)

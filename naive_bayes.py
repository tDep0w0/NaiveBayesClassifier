import math


class NaiveBayes:
    def __init__(self):
        self.class_prob: dict[str, float] = {}
        self.word_prob: dict[str, dict[str, float]] = {}

    def fit(self, X: list[list[str]], y: list[str], vocabulary: set[str], a: float):
        if len(X) != len(y):
            raise Exception("The number of documents and labels must be the same.")

        class_freq: dict[str, int] = {}
        word_freq: dict[str, dict[str, int]] = {}
        total_word_count: dict[str, int] = {}

        for doc, label in zip(X, y):
            class_freq[label] = class_freq.get(label, 0) + 1
            total_word_count[label] = total_word_count.get(label, 0) + len(doc)

            if label not in word_freq:
                word_freq[label] = {}

            for word in doc:
                word_freq[label][word] = word_freq[label].get(word, 0) + 1

        n = len(y)
        vocab_size = len(vocabulary)

        for label, freq in class_freq.items():
            self.class_prob[label] = freq / n

        for label, word_count in word_freq.items():
            if label not in self.word_prob:
                self.word_prob[label] = {}

            for word in vocabulary:
                self.word_prob[label][word] = (word_count.get(word, 0) + a) / (
                    total_word_count[label] + vocab_size
                )

    def predict(self, new: list[str]) -> str:
        max_prob = -math.inf
        result = ""

        for label, prob in self.class_prob.items():
            class_pr = math.log(prob)

            for word in new:
                class_pr += math.log(self.word_prob[label].get(word, 1))

            if class_pr >= max_prob:
                result = label
                max_prob = class_pr

        return result

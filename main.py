from utils import load_training_set, load_test_set
from naive_bayes import NaiveBayes


if __name__ == "__main__":
    (pos_train, neg_train, vocab) = load_training_set(1, 1)
    (pos_test, neg_test) = load_test_set(1, 1)

    X = pos_train + neg_train
    y = ["positive"] * len(pos_train) + ["negative"] * len(neg_train)

    classifier = NaiveBayes()
    classifier.fit(X, y, vocab, a=1)

    tp = tn = fp = fn = 0

    for doc in pos_test:
        prediction = classifier.predict(doc)
        if prediction == "positive":
            tp += 1
        elif prediction == "negative":
            fn += 1
        else:
            raise Exception(f"Invalid prediction: {prediction}")

    for doc in neg_test:
        prediction = classifier.predict(doc)
        if prediction == "negative":
            tn += 1
        elif prediction == "positive":
            fp += 1
        else:
            raise Exception(f"Invalid prediction: {prediction}")

    print(f"True Positives: {tp}")
    print(f"True Negatives: {tn}")
    print(f"False Positives: {fp}")
    print(f"False Negatives: {fn}")

    accuracy = (tp + tn) / (tp + tn + fp + fn)
    print(f"Accuracy: {accuracy}")

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    print(f"Precision: {precision}")

    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    print(f"Recall: {recall}")

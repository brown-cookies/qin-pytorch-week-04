from sklearn.dummy import DummyClassifier

from src.eval import compute_metrics


def most_frequent_baseline(split) -> dict:
    train_texts, y_train = zip(*split.train)
    val_texts, y_val = zip(*split.val)

    model = DummyClassifier(strategy="most_frequent")
    model.fit(train_texts, y_train)
    y_pred = model.predict(val_texts)

    return compute_metrics(y_val, y_pred, split.n_classes)

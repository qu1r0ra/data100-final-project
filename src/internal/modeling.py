from sklearn.linear_model import LogisticRegression


def train_logreg(X, y):
    model = LogisticRegression(max_iter=300)
    model.fit(X, y)
    return model

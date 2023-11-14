import numpy as np
import pandas as pd
import datetime
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score


def get_dummy_event_log():
    X = pd.DataFrame.from_dict(
        data={},
        orient='index',
        columns=['case:concept:name',
                 'concept:name',
                 'time:timestamp']
    )

    ts = datetime.datetime.now()

    for i in range(0, 100):
        rnd_case_len = np.random.randint(3, 10)

        for j in range(0, rnd_case_len):
            ts = ts + datetime.timedelta(0, 30)
            act = np.random.choice(["A", "B", "C", "D", "E"], 1, p=[0.1, 0.2, 0.2, 0.4, 0.1])[0]
            new_row = {'case:concept:name': i, 'concept:name': act, 'time:timestamp': ts}
            X = X.append(new_row, ignore_index=True)

    return X


def one_hot_act(act):
    if act == "A":
        return [1, 0, 0, 0, 0]
    elif act == "B":
        return [0, 1, 0, 0, 0]
    elif act == "C":
        return [0, 0, 1, 0, 0]
    elif act == "D":
        return [0, 0, 0, 1, 0]
    elif act == "E":
        return [0, 0, 0, 0, 1]


def get_data_set(X):
    traces = []
    prefixes = []
    y = []

    for case in X['case:concept:name'].unique():
        X_tmp = X[X['case:concept:name'] == case]
        traces.append(X_tmp['concept:name'].tolist())

    prefixes = []
    for trace in traces:
        for i in range(1, len(trace)):
            prefixes.append(trace[:i])
            y.append(trace[i])

    X = np.zeros((len(y), 5 * 10))
    for i, prefix in enumerate(prefixes):
        vec = []
        for act in prefix:
            vec = vec + one_hot_act(act)
        X[i, 0:len(vec)] = vec

    return X, y


def train_rf(X_train, y_train):
    model = RandomForestClassifier()
    model.fit(X_train, y_train)
    return model


def train_xgb(X_train, y_train):
    model = XGBClassifier(objective='multi:softprob')
    model.fit(X_train, y_train)
    return model


def train_dt(X_train, y_train):
    model = DecisionTreeClassifier()
    model.fit(X_train, y_train)
    return model


def train_rf(X_train, y_train):
    model = RandomForestClassifier()
    model.fit(X_train, y_train)
    return model


def train_knn(X_train, y_train):
    model = KNeighborsClassifier()
    model.fit(X_train, y_train)
    return model


def train_svm(X_train, y_train):
    model = LinearSVC()
    model.fit(X_train, y_train)
    return model


def train_lr(X_train, y_train):
    model = LogisticRegression()
    model.fit(X_train, y_train)
    return model


def train_nb(X_train, y_train):
    model = GaussianNB()
    model.fit(X_train, y_train)
    return model


def train_knn(X_train, y_train):
    model = KNeighborsClassifier()
    model.fit(X_train, y_train)
    return model


if __name__ == "__main__":
    algos = ["rf", "dt", "rf", "knn", "svm", "lr", "nb", "xgb"]

    X = get_dummy_event_log()
    X, y = get_data_set(X)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.8, random_state=None)

    for algo in algos:
        if algo == "rf":
            model = train_rf(X_train, y_train)
        elif algo == "xgb":
            y_train = [np.argmax(one_hot_act(v)) for v in y_train]
            y_test = [np.argmax(one_hot_act(v)) for v in y_test]
            model = train_xgb(X_train, y_train)
        elif algo == "dt":
            model = train_dt(X_train, y_train)
        elif algo == "rf":
            model = train_rf(X_train, y_train)
        elif algo == "knn":
            model = train_knn(X_train, y_train)
        elif algo == "svm":
            model = train_svm(X_train, y_train)
        elif algo == "lr":
            model = train_lr(X_train, y_train)
        elif algo == "nb":
            model = train_nb(X_train, y_train)

        y_pred_train = model.predict(X_train)
        y_pred_test = model.predict(X_test)

        print(algo)
        print(f'Accuracy train: {accuracy_score(y_true=y_train, y_pred=y_pred_train)}')
        print(f'Accuracy test: {accuracy_score(y_true=y_test, y_pred=y_pred_test)}')
        print(f'Balanced accuracy train: {balanced_accuracy_score(y_true=y_train, y_pred=y_pred_train)}')
        print(f'Balanced accuracy test: {balanced_accuracy_score(y_true=y_test, y_pred=y_pred_test)}')
        print()

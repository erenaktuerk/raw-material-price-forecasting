from sklearn.multioutput import MultiOutputRegressor
from xgboost import XGBRegressor

class DirectMultiHorizon:

    def _init_(self):
        self.model = MultiOutputRegressor(XGBRegressor())

    def train(self, X, y):
        self.model.fit(X, y)

    def predict(self, X):
        return self.model.predict(X)
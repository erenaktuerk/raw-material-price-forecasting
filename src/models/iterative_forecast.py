from xgboost import XGBRegressor

class IterativeForecast:

    def _init_(self):
        self.model = XGBRegressor()

    def train(self, X, y):
        self.model.fit(X, y)

    def predict_one_step(self, X):
        return self.model.predict(X)
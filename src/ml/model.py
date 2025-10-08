import pickle
import os

def load_model():
    model_path = os.path.join(os.path.dirname(__file__), 'flute_tuning_model.pkl')
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    return model

def predict_tuning(model, pitch):
    pred = model.predict([[pitch]])
    return pred[0]
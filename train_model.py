import numpy as np
import pickle
from sklearn.ensemble import RandomForestClassifier

# Dummy data: [pitch], label
X = np.array([[438], [440], [442], [430], [450], [441], [439], [445]])
y = ['Flat', 'In Tune', 'Sharp', 'Flat', 'Sharp', 'In Tune', 'Flat', 'Sharp']

# Model train karo
model = RandomForestClassifier()
model.fit(X, y)

# Model ko save karo
with open('flute_tuning_model.pkl', 'wb') as f:
    pickle.dump(model, f)
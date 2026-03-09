import pandas as pd
import numpy as np

data = pd.DataFrame(np.random.randn(5, 3), columns=['A', 'B', 'C'])
print(data)

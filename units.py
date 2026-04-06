import numpy as np


def ensuer_2d(x):
  x = np.array(x)
  if x.dim == 1:
    x = x.reshape(1, -1)
  
  return x
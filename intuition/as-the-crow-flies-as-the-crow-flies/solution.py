def distance(a, b):
    # a, b: points as lists, e.g. [0, 0] and [3, 4]
    # return how far apart they are
    import numpy as np
    n = len(a)
    i = 0
    l = 0
    while i < n:
        l += (a[i] - b[i])**2
        i += 1

    return np.sqrt(l)

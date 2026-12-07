def wrongness(forecast, actual):
    import numpy as np
    n = len(forecast)
    i = 0
    mean = 0
    while i < n:
        mean += (forecast[i] - actual[i])**2
        i += 1
    return mean/n
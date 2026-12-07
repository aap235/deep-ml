def best_slope(xs, ys):
    # xs, ys: the points, point i is (xs[i], ys[i])
    # return the slope of the line y = slope * x that fits them best
    n = len(xs)
    i = 0
    a = 0
    b = 1e-16
    while i < n:
        a += ys[i]*xs[i]
        b += xs[i] **2
        i += 1
    return a/b


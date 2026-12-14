"""One token per spatial location, with frames concatenated in time order."""


def temporal(x):
    b, t, h, w, c = x.shape
    return x.permute(0, 2, 3, 1, 4).reshape(b, h * w, t * c)


def spatial_first(x):
    positions = x.flatten(start_dim=2, end_dim=3)
    return positions.transpose(1, 2).flatten(-2)


def direct(x):
    b, t, h, w, c = x.shape
    return x.reshape(b, h * w, t * c)


def channels_first(x):
    b, t, h, w, c = x.shape
    return x.permute(0, 2, 3, 4, 1).reshape(b, h * w, t * c)

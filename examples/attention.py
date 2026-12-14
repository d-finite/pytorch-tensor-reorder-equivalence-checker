"""Split a [batch, tokens, channels] tensor into two attention heads."""


def split(x):
    b, t, c = x.shape
    return x.reshape(b, t, 2, c // 2).transpose(1, 2)


def by_permutation(x):
    return x.reshape(x.size(0), -1, 2, x.size(2) // 2).permute(0, 2, 1, 3)


def direct(x):
    b, t, c = x.shape
    return x.reshape(b, 2, t, c // 2)


def fast_path(x):
    if x.size(1) == 1:
        b, t, c = x.shape
        return x.reshape(b, 2, t, c // 2)
    return x.reshape(x.size(0), x.size(1), 2, -1).transpose(1, 2)


def stale_fast_path(x):
    # The special case for one token was extended to length 7.
    b, t, c = x.shape
    if t == 1 or t == 7:
        return x.reshape(b, 2, t, c // 2)
    return x.reshape(b, t, 2, -1).transpose(1, 2)


# Combining the heads again. The input now has shape [B, heads, T, D].
def merge(x):
    b, h, t, d = x.shape
    return x.transpose(1, 2).reshape(b, t, h * d)


def copy_then_view(x):
    y = x.transpose(1, 2).contiguous()
    return y.view(y.size(0), y.size(1), -1)


def view_only(x):
    b, h, t, d = x.shape
    return x.transpose(1, 2).view(b, t, h * d)

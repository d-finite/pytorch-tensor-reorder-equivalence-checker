"""Two swap identities, with a contiguous copy after each swap."""


def first_pair_first(x):
    return x.transpose(0, 1).contiguous().transpose(2, 3).contiguous()


def last_pair_first(x):
    return x.transpose(2, 3).contiguous().transpose(0, 1).contiguous()


def reverse_from_left(x):
    y = x.transpose(0, 1).contiguous().transpose(1, 2).contiguous()
    return y.transpose(0, 1).contiguous()


def reverse_from_right(x):
    y = x.transpose(1, 2).contiguous().transpose(0, 1).contiguous()
    return y.transpose(1, 2).contiguous()

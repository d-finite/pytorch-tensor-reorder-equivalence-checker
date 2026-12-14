"""Our candidate rewrites of the two functions in upstream.py."""


def shuffle(x, groups):
    return x.unflatten(1, (groups, -1)).swapaxes(1, 2).flatten(1, 2)


def inverse_shuffle(x, groups):
    # Split by group size first. A square grid hides the difference.
    return x.unflatten(1, (-1, groups)).swapaxes(1, 2).flatten(1, 2)


def partition(x, window_size):
    rows = x.unflatten(1, (-1, window_size))
    grid = rows.unflatten(3, (-1, window_size))
    return grid.movedim(3, 2).flatten(0, 2)


def column_major(x, window_size):
    # Preserve every window, but enumerate them column by column.
    rows = x.unflatten(1, (-1, window_size))
    grid = rows.unflatten(3, (-1, window_size))
    return grid.movedim(3, 1).flatten(0, 2)

"""Swin-style 2x2 windows on an already padded NHWC image. See REPORT.md."""

import torch


def windows(x):
    b, h, w, c = x.shape
    grid = x.reshape(b, h // 2, 2, w // 2, 2, c)
    return grid.permute(0, 1, 3, 2, 4, 5).reshape(-1, 4, c)


def by_transpose(x):
    b, h, w, c = x.size()
    grid = torch.reshape(x, (b, h // 2, 2, w // 2, 2, c))
    ordered = torch.transpose(grid, 2, 3)
    return ordered.flatten(0, 2).flatten(1, 2)


def four_in_a_row(x):
    return x.reshape(-1, 4, x.shape[-1])


def column_first(x):
    b, h, w, c = x.shape
    grid = x.reshape(b, h // 2, 2, w // 2, 2, c)
    return grid.permute(0, 1, 3, 4, 2, 5).reshape(-1, 4, c)


def keep_batch(x):
    b, h, w, c = x.shape
    grid = x.reshape(b, h // 2, 2, w // 2, 2, c)
    return grid.transpose(2, 3).reshape(b, -1, 4, c)


def untouched(x):
    return x


def round_trip(x):
    b, h, w, c = x.shape
    grid = x.reshape(b, h // 2, 2, w // 2, 2, c)
    packed = grid.transpose(2, 3).reshape(-1, 4, c)
    blocks = packed.reshape(b, h // 2, w // 2, 2, 2, c)
    return blocks.transpose(2, 3).reshape(b, h, w, c)

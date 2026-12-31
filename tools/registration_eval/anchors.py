"""Similarity maps of frames as matrices, and their distance over an image."""
import numpy as np


def matrix(parts):
    x, y, angle, scale = parts
    c, s = scale*np.cos(angle), scale*np.sin(angle)
    return np.array([[c, -s, x], [s, c, y], [0., 0., 1.]])


def corner_distance(a, b, shape):
    h, w = shape
    points = np.array([[0, w-1, 0, w-1], [0, 0, h-1, h-1], [1, 1, 1, 1]])
    return float(np.linalg.norm(((a-b) @ points)[:2], axis=0).max())

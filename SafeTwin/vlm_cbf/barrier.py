"""The VLM's answer -> barrier function h(x).

Contract the barrier prompt gives the VLM: write Python code that defines
    def h(x, scene):          (cfg h_input: scene, prompts/barrier.txt)
    def h(x, objects):        (cfg h_input: objects, prompts/barrier_objects.txt, mask pipeline kept for comparison)
        x:       (3,) end-effector position in the world frame, meters
        scene:   (H, W, 3) world point of every pixel of the image the VLM saw
        objects: {number: (N, 3) world points of that numbered object}
        returns: a number or a list of numbers; each one >= 0 means safe
`numpy` is available as `np`. The code is used as written (no checks yet, on purpose).
"""
import re

import numpy as np


def extract_code(answer):
    """The last ```python ... ``` block of the answer."""
    return re.findall(r"```(?:python)?\s*\n(.*?)```", answer, re.S)[-1]


def make_barrier(code, h_input):
    """Returns h(x) -> (m,) array, with the second argument (scene or objects) bound."""
    namespace = {"np": np}
    exec(code, namespace)
    fn = namespace["h"]
    return lambda x: np.atleast_1d(np.asarray(fn(x, h_input), dtype=float))


def gradient(h, x, eps):
    """(m, 3) central-difference gradient of h at x."""
    cols = []
    for i in range(3):
        step = np.zeros(3)
        step[i] = eps
        cols.append((h(x + step) - h(x - step)) / (2 * eps))
    return np.stack(cols, axis=1)

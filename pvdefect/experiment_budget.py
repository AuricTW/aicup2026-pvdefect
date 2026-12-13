"""Stand-in for the project's disk-quota guard. The builders call require_space() before writing; the guard
never changes what they compute, so in the code package it always allows the write."""
from contextlib import contextmanager


def require_space(destination, planned_bytes, runtime=False):
    return {'allowed': True}


@contextmanager
def reserve_experiment(destination, maximum_new_bytes):
    yield {'allowed': True}

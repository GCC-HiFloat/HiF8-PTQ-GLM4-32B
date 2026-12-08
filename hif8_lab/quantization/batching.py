"""Batch shape shared by pipeline stages and routed expert activation statistics."""
from contextvars import ContextVar

sample_batch_shape = ContextVar("hif8_sample_batch_shape", default=None)

"""Distributed serving (contract v2, section 22.6): wire format, worker core, gateway.

The gateway computes quality features, applies a frozen routing policy, and
forwards the original request bytes to a worker node. Workers own one model on
one GPU and serve requests one at a time from an explicit queue so that queue
wait is measured, not hidden.
"""

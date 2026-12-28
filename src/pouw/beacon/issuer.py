"""ISSUE_KEYS, the protocol's Algorithm 3: fresh keys that nobody can know before they are issued.

The activations key seeds the activations' noise and every tile's hash, so
work done under it can't have been done before it was issued. The weights key
changes far less often, so the prover adds noise to its weights once for many
activations keys.
"""

from __future__ import annotations

import os
import threading
import time

from ..upstream import LISTED_WEIGHTS_KEYS, ActivationsKey, Keys, RandomBytes, WeightsKey


class KeyIssuer:
    """Issues a new activations key every a_interval_s and a new weights key every w_interval_s.

    A weights key stays listed for LISTED_WEIGHTS_KEYS intervals. The issuer
    remembers the keys it issued for keep_s, which bounds what a verifier that
    looks them up has to hold.
    """

    def __init__(
        self, a_interval_s: float, w_interval_s: float, keep_s: float = 0, random_bytes: RandomBytes = os.urandom
    ):
        self.a_interval_s = a_interval_s
        self.w_interval_s = w_interval_s
        self.keep_s = keep_s
        self.random_bytes = random_bytes
        self._issued: dict[ActivationsKey, Keys] = {}
        self._current: Keys | None = None
        self._renewed_at = 0.0
        self._weights_keys: tuple[WeightsKey, ...] = ()
        self._lock = threading.Lock()

    def issue(self, now: float | None = None) -> Keys:
        """The current keys: new ones if there are none, they are a_interval_s old, or the clock ran backward."""
        now = time.time() if now is None else now
        with self._lock:
            if self._current is None or not 0 <= now - self._renewed_at < self.a_interval_s:
                self._renewed_at = now
                weights_keys = self._weights_keys_at(now)
                self._current = Keys(ActivationsKey.new(weights_keys[0], now, self.random_bytes), weights_keys)
                self._issued = {a: keys for a, keys in self._issued.items() if keys.issued_at >= now - self.keep_s}
                self._issued[self._current.activations_key] = self._current
            return self._current

    def lookup(self, activations_key: ActivationsKey) -> Keys | None:
        """The keys issued with this activations key, if the issuer still remembers them."""
        with self._lock:
            return self._issued.get(activations_key)

    def _weights_keys_at(self, now: float) -> tuple[WeightsKey, ...]:
        """The listed weights keys, with a new one if the newest is w_interval_s old, and without the expired."""
        keys = self._weights_keys
        if keys and now < keys[0].issued_at:
            keys = ()  # the clock ran backward, and each key has to name the one before it
        if not keys or now - keys[0].issued_at >= self.w_interval_s:
            keys = (WeightsKey.new(keys[0] if keys else None, now, self.random_bytes), *keys)
        lifetime_s = LISTED_WEIGHTS_KEYS * self.w_interval_s
        self._weights_keys = tuple(key for key in keys if now - key.issued_at < lifetime_s)
        return self._weights_keys

import time
import threading

from collections import deque

import streamlit as st

class QuotaExceeded(Exception):
    pass

class RateLimiter:

    def __init__(self):

        self.calls = deque()
        self.lock = threading.Lock()

    def reserve(self, per_minute, per_day):

        now = time.monotonic()

        with self.lock:

            # Remove calls older than 24 hours.
            while (
                self.calls
                and now - self.calls[0] >= 86400
            ):
                self.calls.popleft()

            recent_calls = sum(
                now - timestamp < 60
                for timestamp in self.calls
            )

            if recent_calls >= per_minute:
                raise QuotaExceeded(
                    "The app is temporarily busy. "
                    "Please try again in a minute."
                )

            if len(self.calls) >= per_day:
                raise QuotaExceeded(
                    "The demo's daily API allowance "
                    "has been reached."
                )

            self.calls.append(now)

@st.cache_resource
def get_rate_limiter():

    return RateLimiter()

def reserve_model_call():

    session_limit = int(
        st.secrets.get("MAX_SESSION_CALLS", 12)
    )

    used = st.session_state.get("model_calls", 0)

    if used >= session_limit:
        raise QuotaExceeded(
            "You have reached the model-call "
            "limit for this session."
        )

    get_rate_limiter().reserve(
        per_minute=int(
            st.secrets.get("MAX_CALLS_PER_MINUTE", 4)
        ),
        per_day=int(
            st.secrets.get("MAX_CALLS_PER_DAY", 30)
        )
    )

    st.session_state.model_calls = used + 1
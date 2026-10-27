import time


def wait_until(pred, timeout=2.0, poll=0.002):
    t_end = time.perf_counter() + timeout
    while time.perf_counter() < t_end:
        if pred():
            return True
        time.sleep(poll)
    return bool(pred())

class _Delivery:
    def __init__(self, value, *, ready=False, error=None):
        self.value, self.ready, self.error = value, ready, error
        self.calls = 0

    def done(self):
        return self.ready

    def result(self):
        self.calls += 1
        if self.error is not None:
            raise self.error
        return self.value

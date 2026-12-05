"""Frontend-owned diagnostics. No native initialization is required."""


class PolygradWarning(UserWarning):
    """A successful C operation with an owned, machine-readable caveat."""
    def __init__(self, diagnostic):
        self.diagnostic = dict(diagnostic)
        self.code = diagnostic['code']
        super().__init__(diagnostic['message'])


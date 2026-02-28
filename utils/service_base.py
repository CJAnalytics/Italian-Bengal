"""
Base class for service objects with injectable DB session.
"""
import datetime
from database import get_session


class ServiceBase:
    """Provides a ``session`` property that returns a DB session.

    By default, calls ``get_session()`` each time.  Tests (or other callers)
    can inject a specific session via the setter::

        svc = SomeService()
        svc.session = test_session
    """

    def __init__(self):
        self.today = datetime.date.today()
        self._session_override = None

    @property
    def session(self):
        return self._session_override if self._session_override is not None else get_session()

    @session.setter
    def session(self, value):
        self._session_override = value

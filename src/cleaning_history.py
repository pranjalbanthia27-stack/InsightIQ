
from datetime import datetime


class CleaningHistory:

    def __init__(self, df, max_steps=10):
        if max_steps < 1:
            raise ValueError("max_steps must be positive.")

        self.original = df.copy(deep=True)
        self.states = [df.copy(deep=True)]
        self.operations = []
        self.position = 0
        self.max_steps = max_steps

    def current(self):
        return self.states[self.position].copy(deep=True)

    def add_step(self, df, operation):

        before = self.current()
        after = df.copy(deep=True)

        record = {
            "Operation": operation,
            "Time": datetime.now().strftime(
                "%Y-%m-%d %H:%M:%S"
            ),
            "Rows Before": len(before),
            "Rows After": len(after),
            "Columns Before": before.shape[1],
            "Columns After": after.shape[1],
            "Missing Before": int(
                before.isna().sum().sum()
            ),
            "Missing After": int(
                after.isna().sum().sum()
            )
        }

        self.states = self.states[:self.position + 1]
        self.operations = self.operations[:self.position]

        self.states.append(after)
        self.operations.append(record)
        self.position += 1

        if len(self.operations) > self.max_steps:
            self.states.pop(0)
            self.operations.pop(0)
            self.position -= 1

        return self.current()

    def can_undo(self):
        return self.position > 0

    def can_redo(self):
        return self.position < len(self.states) - 1

    def undo(self):
        if self.can_undo():
            self.position -= 1

        return self.current()

    def redo(self):
        if self.can_redo():
            self.position += 1

        return self.current()

    def reset(self):
        self.states = [self.original.copy(deep=True)]
        self.operations = []
        self.position = 0

        return self.current()

    def get_history(self):
        return [
            record.copy()
            for record in self.operations[:self.position]
        ]

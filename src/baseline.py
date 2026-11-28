"""
Fixed-Time Baseline Controller (Present Traffic System)
Cycles sequentially through Directions A -> B -> C -> D with a fixed 30-second timer
for each direction, regardless of how many vehicles or ambulances are waiting.
"""


class FixedTimeController:
    """
    Present Fixed-Timer Traffic Signal Controller:
      Direction A = 30 sec
      Direction B = 30 sec
      Direction C = 30 sec
      Direction D = 30 sec
    """

    def __init__(self, fixed_green_sec=30):
        self.fixed_green_sec = fixed_green_sec
        self.current_index = -1

    def reset(self):
        self.current_index = -1

    def select_action(self, state=None):
        """Cycles strictly in order: A (0) -> B (1) -> C (2) -> D (3)."""
        self.current_index = (self.current_index + 1) % 4
        return self.current_index

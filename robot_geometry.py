"""Measured geometry of the gripper and the tool tip."""
from dataclasses import dataclass, field
from typing import Set


@dataclass
class RobotGeometry:

    tool_tip_offset_z: float = 0.15
    """Distance from the wrist link to the fingertip along z, in metres."""

    safe_z_tip: float = 0.35
    """Cruise height of the fingertip above the highest pile."""

    right_finger_links: Set[int] = field(default_factory=lambda: {1, 2, 3, 4, 5})
    left_finger_links: Set[int] = field(default_factory=lambda: {6, 7, 8, 9, 10})

    def tip_to_ee(self, tip_pos):
        return (float(tip_pos[0]),
                float(tip_pos[1]),
                float(tip_pos[2]) + self.tool_tip_offset_z)


    def classify_finger_link(self, link_idx: int) -> str:
        if link_idx in self.left_finger_links:
            return 'left'
        if link_idx in self.right_finger_links:
            return 'right'
        return 'other'

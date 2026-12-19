"""SE(3) averaging for independent camera trajectories."""


class RefinementMean:
    """Average optimization iterates, never neighboring exposures or scans."""

    def __init__(self, reference, density):
        import numpy as np

        self.reference = reference
        self.count = 0
        self.total = np.zeros((len(reference.camera), 6), dtype=np.float64)
        self.density = density

    def accumulate(self, state, density):
        import numpy as np
        from src.soft_rig_ba import se_log

        self.total += se_log(state.camera @ np.linalg.inv(self.reference.camera))
        self.count += 1

    def result(self):
        from src.soft_rig_ba import State, se_exp

        a = self.reference
        return State(se_exp(self.total / self.count) @ a.camera, None, a.lidar, None), self.density

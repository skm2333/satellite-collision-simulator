import numpy as np


def mechanical_energy(state: dict[str, np.ndarray], parameters: dict) -> float:
    """MATLAB `mechanical_energy.m`: translational plus rotational kinetic energy."""
    robot = parameters["robot"]
    target = parameters["target"]
    robot_energy = 0.5 * robot["mass"] * (state["vRobot"] @ state["vRobot"]) + 0.5 * state["wRobot"] @ robot["inertia"] @ state["wRobot"]
    target_energy = 0.5 * target["mass"] * (state["vTarget"] @ state["vTarget"]) + 0.5 * state["wTarget"] @ target["inertia"] @ state["wTarget"]
    return float(robot_energy + target_energy)

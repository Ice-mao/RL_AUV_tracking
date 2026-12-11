import torch

from utracker.sim.target_pilot import PilotCfg, TargetPilot


def _run(seconds=120.0, E=64, dt=0.05):
    """Kinematic vehicle (first-order velocity lag) in a 12 x 6 x 3 m box with a pillar; distance = to the pillar
    and the walls."""
    g = torch.Generator().manual_seed(0)
    lo, hi = torch.tensor([[-6.0, -3.0, 0.0]]).repeat(E, 1), torch.tensor([[6.0, 3.0, 3.0]]).repeat(E, 1)
    pillar = torch.tensor([2.0, 0.0])

    def dist(p):
        d_walls = torch.minimum(p - lo[:, None], hi[:, None] - p).amin(-1)
        d_pillar = torch.linalg.norm(p[..., :2] - pillar, dim=-1) - 0.4
        return torch.minimum(d_walls, d_pillar)

    pilot = TargetPilot(E, "cpu", PilotCfg(), g)
    pilot.reset(torch.arange(E), lo, hi)
    pos = torch.tensor([[-3.0, 0.0, 1.5]]).repeat(E, 1)
    yaw = torch.zeros(E)
    vel = torch.zeros(E, 4)
    min_d, modes, path = float("inf"), torch.zeros(7), []
    for _ in range(int(seconds / dt)):
        cmd = pilot.step(dt, pos, yaw, lo, hi, dist)
        vel += (cmd - vel) * (1 - torch.exp(torch.tensor(-dt / 0.4)))
        c, s = torch.cos(yaw), torch.sin(yaw)
        pos = pos + dt * torch.stack([c * vel[:, 0] - s * vel[:, 1], s * vel[:, 0] + c * vel[:, 1], vel[:, 2]], -1)
        yaw = yaw + dt * vel[:, 3]
        min_d = min(min_d, float(dist(pos[:, None])[:, 0].min()))
        modes += torch.bincount(pilot.mode, minlength=7)
        path.append(pos.clone())
    return torch.stack(path, 1), min_d, modes


def test_pilot_stays_in_water_and_avoids_obstacles():
    path, min_d, modes = _run()
    assert min_d > 0.0, min_d  # never touched a wall or the pillar (vehicle radius handled by clearance margins)
    span = path.amax(1) - path.amin(1)
    assert float(span[:, 0].median()) > 4.0 and float(span[:, 1].median()) > 2.0  # explores the pool
    assert (modes > 0).all()  # every manoeuvre occurs

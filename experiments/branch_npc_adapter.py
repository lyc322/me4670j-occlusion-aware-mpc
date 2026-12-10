"""Use the team's learned 2 s NPC displacement model with causal LiDAR features."""

import numpy as np

from experiments.floorplan_npc_learning import FEATURES, HORIZON


class OnlineNPC:
    def __init__(self, plan, models):
        self.plan = plan
        self.models = models
        self.previous = {}
        self.displacements = {}

    def update(self, now, tracks):
        rows = []
        for track in tracks:
            vx, vy = track.vel
            speed = np.hypot(vx, vy)
            heading = np.arctan2(vy, vx) if speed > 1e-6 else 0.
            before, stamp = self.previous.get(track.id, (track.vel, now - .1))
            acceleration = min(2., np.linalg.norm(track.vel - before) / max(.05, now - stamp))
            room = self.plan.room_of(track.pos)
            local = (track.pos - self.plan.room_centre(room)) / self.plan.room_half(room)
            door = min(self.plan.doors, key=lambda d: np.linalg.norm(track.pos - (d.x, d.y)))
            delta = np.asarray([door.x, door.y]) - track.pos
            angle = np.arctan2(delta[1], delta[0]) - heading
            rows.append(dict(vx=vx, vy=vy, speed=speed, accel=acceleration,
                             head_sin=np.sin(heading), head_cos=np.cos(heading),
                             room_x=local[0], room_y=local[1], door_dist=np.linalg.norm(delta),
                             door_sin=np.sin(angle), door_cos=np.cos(angle), time=now))
        self.previous = {t.id: (t.vel.copy(), now) for t in tracks}
        if rows:
            x = np.array([[row[k] for k in FEATURES] for row in rows])
            y = np.stack([self.models[name].predict(x) for name in ("reg_x","reg_y")], axis=1)
            self.displacements = {tr.id: displacement for tr, displacement in zip(tracks,y)}
        else:
            self.displacements.clear()

    def forecast(self, tracks, times):
        weight = .70 * np.minimum(1., times/HORIZON)[:, None]
        return np.asarray([
            tr.pos + times[:,None] * ((1.-weight) * tr.vel
                + weight * self.displacements.get(tr.id, HORIZON*tr.vel) / HORIZON)
            for tr in tracks])

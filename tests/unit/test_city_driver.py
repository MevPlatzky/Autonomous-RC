"""Traffic rules: what the car decides for given sightings. A tiny car model stands in for the simulator."""

from __future__ import annotations

from dataclasses import replace

import pytest

from autonomous_rc.behavior import CityDriver, Meaning, Sighting
from autonomous_rc.config import AppConfig, load_config
from autonomous_rc.core.types import ControlCommand
from autonomous_rc.perception.types import LaneEstimate, TrackingStatus

DT = 0.04


@pytest.fixture(scope="module")
def config() -> AppConfig:
    return load_config("config.city.yaml")


class Road:
    """Drives straight on by the driver's own car model and reports things at their true distances."""

    def __init__(self, config: AppConfig) -> None:
        self.driver = CityDriver(config)
        self.now = 0.0
        self.reasons: list[str] = []

    @property
    def way(self) -> float:
        return self.driver._driven

    @property
    def speed(self) -> float:
        return self.driver._car.speed

    def drive(self, seconds: float, *things: tuple[Meaning, float, float, float, float | None], until: float = 9.0) -> None:
        for _ in range(round(seconds / DT)):
            if self.way > until:
                return
            seen = [Sighting(m, at - self.way, side, self.now, width, value) for m, at, side, width, value in things if 0.05 < at - self.way < 0.6]
            self.reasons.append(self.driver.observe(seen, self.now).reason)
            command = self.driver.limit(ControlCommand(50.0, 60.0))
            self.driver.note_sent(command, self.now)
            self.now += DT


def test_a_free_road_changes_only_the_top_speed(config: AppConfig) -> None:
    road = Road(config)
    road.drive(4.0)
    assert set(road.reasons) == {"free road"}
    assert road.speed == pytest.approx(config.behavior.top_mps, abs=0.02)


def test_stops_before_a_stop_sign_waits_and_goes_on(config: AppConfig) -> None:
    road = Road(config)
    sign = (Meaning.STOP, 1.0, 0.13, 0.035, None)
    road.drive(20.0, sign, until=0.93 - config.behavior.sign_gap_m)
    stood = 0
    for _ in range(200):
        road.drive(DT, sign)
        stood += abs(road.speed) < 0.02
    assert stood * DT >= config.behavior.stop_wait_s
    assert road.way > 1.0


def test_red_light_holds_the_car_until_green(config: AppConfig) -> None:
    road = Road(config)
    road.drive(10.0, (Meaning.RED_LIGHT, 1.0, 0.13, 0.07, None))
    assert road.speed == pytest.approx(0.0, abs=0.005)
    assert 0.02 < 1.0 - road.way - config.behavior.light_gap_m + 0.05 < 0.12
    road.drive(3.0)  # out of sight is not green
    assert road.speed == pytest.approx(0.0, abs=0.005)
    road.drive(3.0, (Meaning.GREEN_LIGHT, 1.0, 0.13, 0.07, None))
    assert road.way > 1.0


def test_one_wrong_detection_does_not_stop_the_car(config: AppConfig) -> None:
    road = Road(config)
    road.drive(2.0)
    road.drive(DT, (Meaning.PERSON, road.way + 0.3, 0.0, 0.03, None))
    road.drive(2.0)
    assert "person on the road" not in road.reasons


def test_waits_for_a_person_and_goes_when_the_road_is_free(config: AppConfig) -> None:
    road = Road(config)
    road.drive(8.0, (Meaning.PERSON, 1.0, 0.02, 0.03, None))
    assert road.speed == pytest.approx(0.0, abs=0.005) and 0.03 < 1.0 - road.way < 0.25
    road.drive(6.0)
    assert road.way > 1.1


@pytest.mark.parametrize(("side", "sign"), [(0.05, -1.0), (-0.05, 1.0)])
def test_drives_around_an_obstacle_on_its_free_side(config: AppConfig, side: float, sign: float) -> None:
    road = Road(config)
    thing = (Meaning.OBSTACLE, 1.0, side, 0.03, None)
    road.drive(12.0, thing, until=0.97)
    offset = road.driver.decision.offset_m
    least = 0.5 * 0.03 + 0.5 * config.behavior.car_width_m + config.behavior.side_margin_m
    assert (offset - side) * sign >= least - 0.002
    assert abs(offset) + 0.5 * config.behavior.car_width_m <= config.behavior.half_road_m


def test_does_not_cross_the_middle_line_where_it_is_forbidden(config: AppConfig) -> None:
    road = Road(replace(config, behavior=replace(config.behavior, may_cross_line=False)))
    road.drive(10.0, (Meaning.OBSTACLE, 1.0, 0.05, 0.03, None))
    assert road.speed == pytest.approx(0.0, abs=0.005) and road.way < 0.95
    assert road.reasons[-1] == "road is blocked"


def test_speed_sign_and_its_end(config: AppConfig) -> None:
    road = Road(config)
    signs = (Meaning.SPEED_LIMIT, 0.6, 0.13, 0.035, 30.0), (Meaning.END_LIMIT, 1.2, 0.13, 0.035, None)
    road.drive(20.0, *signs, until=1.0)
    assert road.speed == pytest.approx(30.0 * config.behavior.mps_per_sign_unit, abs=0.02)
    road.drive(20.0, *signs, until=1.7)
    assert road.speed == pytest.approx(config.behavior.top_mps, abs=0.03)


def test_backs_up_only_when_the_config_allows_it(config: AppConfig) -> None:
    def close(cfg: AppConfig) -> list[ControlCommand]:
        driver, now, sent = CityDriver(cfg), 0.0, []
        for _ in range(60):  # it stands 9 cm before an obstacle in its lane
            driver.observe([Sighting(Meaning.OBSTACLE, 0.09, 0.05, now, 0.03)], now)
            sent.append(driver.limit(ControlCommand(50.0, 40.0)))
            driver.note_sent(replace(sent[-1], speed=0.0), now)
            now += DT
        return sent

    assert any(c.reverse for c in close(config))
    never = close(replace(config, throttle=replace(config.throttle, allow_reverse=False)))
    assert not any(c.reverse or c.speed > 0.0 for c in never[5:])


def test_an_old_picture_is_corrected_by_the_way_driven_since(config: AppConfig) -> None:
    road = Road(config)
    road.drive(3.0)
    then, way = road.now - DT, road.way
    road.drive(0.4)
    road.driver.observe([Sighting(Meaning.STOP, 0.5, 0.13, then)], road.now)
    assert road.driver._things[0].distance_m == pytest.approx(0.5 - (road.way - way), abs=0.015)


def test_the_target_moves_left_when_the_car_shall_drive_right(config: AppConfig) -> None:
    driver = CityDriver(config)  # lane_offset_m 0.05
    lane = LaneEstimate(TrackingStatus.TRACKING, True, 0.0, 0.0, 1.0, (320, 230), ((320, 230),), (0, 200, 640, 350), 8, 8, "x")
    assert driver.shift_lane(lane, (640, 360)).lateral_error > 0.1  # the line shall be seen left of the middle
    lost = replace(lane, valid=False, status=TrackingStatus.LOST)
    assert driver.shift_lane(lost, (640, 360)) is lost


def test_behavior_section_is_checked(tmp_path) -> None:
    text = open("config.city.yaml", encoding="utf-8").read()
    for wrong, message in (("  gap: 3\n", "Unknown keys"), ("  sight_m: -1.0\n", "must not be negative")):
        path = tmp_path / "c.yaml"
        path.write_text(text.rstrip() + "\n" + wrong, encoding="utf-8")
        with pytest.raises(ValueError, match=message):
            load_config(path)
    path.write_text(text.replace("lane_offset_m: 0.05", "lane_offset_m: 0.09"), encoding="utf-8")
    with pytest.raises(ValueError, match="over the border"):
        load_config(path)


def test_races_have_no_city_rules() -> None:
    assert load_config("config.live_v6.yaml").behavior.enabled is False
    assert load_config("config.live_v6.yaml").throttle.allow_reverse is False

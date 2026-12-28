import random
import re
import unittest

from opendbc.can import CANPacker, CANParser
from opendbc.car import DT_CTRL, structs
from opendbc.car.structs import CarParams
from opendbc.car.volkswagen import pqcan
from opendbc.car.volkswagen.carcontroller import HCAMitigation
from opendbc.car.volkswagen.interface import CarInterface
from opendbc.car.volkswagen.values import CAR, CanBus, CarControllerParams as CCP, WMI, match_fw_to_car_fuzzy
from opendbc.car.volkswagen.fingerprints import FW_VERSIONS

Ecu = CarParams.Ecu

CHASSIS_CODE_PATTERN = re.compile('[A-Z0-9]{2}')
# TODO: determine the unknown groups
SPARE_PART_FW_PATTERN = re.compile(b'\xf1\x87(?P<gateway>[0-9][0-9A-Z]{2})(?P<unknown>[0-9][0-9A-Z][0-9])(?P<unknown2>[0-9A-Z]{2}[0-9])([A-Z0-9]| )')


class TestVolkswagenHCAMitigation(unittest.TestCase):
  STUCK_TORQUE_FRAMES = round(CCP.STEER_TIME_STUCK_TORQUE / (DT_CTRL * CCP.STEER_STEP))

  def test_same_torque_mitigation(self):
    """Same-torque nudge fires at the threshold, in the correct direction, and resets cleanly."""
    hca_mitigation = HCAMitigation(CCP)

    for actuator_value in (-CCP.STEER_MAX, -1, 0, 1, CCP.STEER_MAX):
      hca_mitigation.update(0, 0)  # Reset mitigation state
      for frame in range(self.STUCK_TORQUE_FRAMES + 2):
        should_nudge = actuator_value != 0 and frame == self.STUCK_TORQUE_FRAMES
        expected_torque = actuator_value - (1, -1)[actuator_value < 0] if should_nudge else actuator_value
        assert hca_mitigation.update(actuator_value, actuator_value) == expected_torque, f"{frame=}"

class TestVolkswagenMQBAccelJerkLimit(unittest.TestCase):
  @staticmethod
  def sent_jerk_limits(v_ego, a_ego, long_active=True):
    CP = CarInterface.get_non_essential_params(CAR.SKODA_SUPERB_MK3)
    CP.openpilotLongitudinalControl = True
    CI = CarInterface(CP)
    CI.update([])  # sets the stock message values the controller forwards
    CI.CS.out.vEgo = v_ego
    CI.CS.out.aEgo = a_ego
    CC = structs.CarControl(enabled=long_active, longActive=long_active)
    _, msgs = CI.CC.update(CC.as_reader(), CI.CS, 0)

    parser = CANParser("vw_mqb", [("ACC_06", 50)], CanBus(CP).pt)
    parser.update([(1, msgs)])
    acc_06 = parser.vl["ACC_06"]
    return round(acc_06["ACC_pos_Sollbeschl_Grad_02"], 2), round(acc_06["ACC_neg_Sollbeschl_Grad_02"], 2)

  def test_upward_limit_falls_with_speed_and_rises_under_braking(self):
    for name, v_ego, a_ego, expected in (
      ("standstill", 0., 0., 1.8),
      ("end of low speed range", 4., 0., 1.8),
      ("between the speed breakpoints", 6.25, 0., 1.2),
      ("start of cruising range", 8.5, 0., 0.6),
      ("highway", 35., 0., 0.6),
      ("highway, accelerating", 35., 1.5, 0.6),
      ("highway, light braking", 35., -0.3, 0.6),
      ("highway, moderate braking", 35., -0.75, 1.1),
      ("highway, firm braking", 35., -1.2, 1.6),
      ("highway, full braking", 35., -3.5, 1.6),
      ("low speed, full braking", 2., -3.5, 1.8),
    ):
      with self.subTest(name):
        sent = self.sent_jerk_limits(v_ego, a_ego)
        assert sent == (expected, 4.0), f"(upward, downward) limit at {v_ego=} {a_ego=}: {sent}, want {(expected, 4.0)}"

  def test_limits_are_zero_when_long_is_inactive(self):
    sent = self.sent_jerk_limits(35., 0., long_active=False)
    assert sent == (0., 0.), f"(upward, downward) limit: {sent}"

class TestVolkswagenMQBFollowDistance(unittest.TestCase):
  @staticmethod
  def car_interface():
    CP = CarInterface.get_non_essential_params(CAR.SKODA_SUPERB_MK3)
    CP.openpilotLongitudinalControl = True
    return CarInterface(CP), CanBus(CP).pt

  def test_distance_switch(self):
    for switch, button in ((1, "gapDecreaseCruise"), (2, "gapIncreaseCruise"), (3, "gapAdjustCruise")):
      with self.subTest(switch=switch):
        CI, bus = self.car_interface()
        packer = CANPacker("vw_mqb")
        events = []
        for frame, value in enumerate((0, switch, switch, 0, 0)):
          msg = packer.make_can_msg("GRA_ACC_01", bus, {"GRA_Verstellung_Zeitluecke": value})
          CS = CI.update([(frame * 10000000 + 1, [msg])])
          events += [(str(be.type), be.pressed) for be in CS.buttonEvents]
        assert events == [(button, True), (button, False)], f"(button, pressed): {events}"

  def test_cluster_shows_distance_for_4_s_after_a_change(self):
    CI, bus = self.car_interface()
    CI.update([])  # sets the stock message values the controller forwards
    parser = CANParser("vw_mqb", [("ACC_02", 17)], bus)

    def sent_distance(bars, frames):
      for _ in range(frames):
        CC = structs.CarControl(hudControl=structs.CarControl.HUDControl(leadDistanceBars=bars))
        _, msgs = CI.CC.update(CC.as_reader(), CI.CS, 0)
        parser.update([(CI.CC.frame * 10000000, msgs)])
      return parser.vl["ACC_02"]["ACC_Gesetzte_Zeitluecke"], parser.vl["ACC_02"]["ACC_Anzeige_Zeitluecke"]

    sent = [
      ("no change for 5 s", sent_distance(2, 500)),
      ("0.5 s after a change", sent_distance(5, 50)),
      ("3.9 s after a change", sent_distance(5, 340)),
      ("4.2 s after a change", sent_distance(5, 30)),
    ]
    assert sent == [
      ("no change for 5 s", (2, 0)),
      ("0.5 s after a change", (5, 1)),
      ("3.9 s after a change", (5, 1)),
      ("4.2 s after a change", (5, 0)),
    ], f"(distance, shown): {sent}"

class TestVolkswagenPQFollowDistance(unittest.TestCase):
  def test_cluster_distance_stops_at_the_third_bar(self):
    packer = CANPacker("vw_pq")
    sent = []
    for distance in range(1, 6):
      parser = CANParser("vw_pq", [("ACC_GRA_Anzeige", 0)], 0)
      parser.update([(1, [pqcan.create_acc_hud_control(packer, 0, 0, 50, 0, distance, False)])])
      sent.append(parser.vl["ACC_GRA_Anzeige"]["ACA_Zeitluecke"])
    assert sent == [3, 4, 5, 5, 5], f"ACA_Zeitluecke for distances 1 to 5: {sent}"

class TestVolkswagenPlatformConfigs(unittest.TestCase):
  def test_spare_part_fw_pattern(self):
    # Relied on for determining if a FW is likely VW
    for platform, ecus in FW_VERSIONS.items():
      with self.subTest(platform=platform.value):
        for fws in ecus.values():
          for fw in fws:
            assert SPARE_PART_FW_PATTERN.match(fw) is not None, f"Bad FW: {fw}"

  def test_chassis_codes(self):
    for platform in CAR:
      with self.subTest(platform=platform.value):
        assert len(platform.config.wmis) > 0, "WMIs not set"
        assert len(platform.config.chassis_codes) > 0, "Chassis codes not set"
        assert all(CHASSIS_CODE_PATTERN.match(cc) for cc in
                   platform.config.chassis_codes), "Bad chassis codes"

        # No two platforms should share chassis codes
        for comp in CAR:
          if platform == comp:
            continue
          assert set() == platform.config.chassis_codes & comp.config.chassis_codes, \
                           f"Shared chassis codes: {comp}"

  def test_custom_fuzzy_fingerprinting(self):
    all_radar_fw = list({fw for ecus in FW_VERSIONS.values() for fw in ecus[Ecu.fwdRadar, 0x757, None]})

    for platform in CAR:
      with self.subTest(platform=platform.name):
        for wmi in WMI:
          for chassis_code in platform.config.chassis_codes | {"00"}:
            vin = ["0"] * 17
            vin[0:3] = wmi
            vin[6:8] = chassis_code
            vin = "".join(vin)

            # Check a few FW cases - expected, unexpected
            for radar_fw in random.sample(all_radar_fw, 5) + [b'\xf1\x875Q0907572G \xf1\x890571', b'\xf1\x877H9907572AA\xf1\x890396']:
              should_match = ((wmi in platform.config.wmis and chassis_code in platform.config.chassis_codes) and
                              radar_fw in all_radar_fw)

              live_fws = {(0x757, None): {radar_fw}}
              matches = match_fw_to_car_fuzzy(live_fws, vin, FW_VERSIONS)

              expected_matches = {platform} if should_match else set()
              assert expected_matches == matches, "Bad match"

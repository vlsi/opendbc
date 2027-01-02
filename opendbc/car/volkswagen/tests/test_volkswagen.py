import random
import re
import unittest

from opendbc.can import CANPacker, CANParser
from opendbc.car import Bus, DT_CTRL, structs
from opendbc.car.can_definitions import CanData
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

class TestVolkswagenMQBGasOverride(unittest.TestCase):
  PID, STOPPING, OFF = (getattr(structs.CarControl.Actuators.LongControlState, state) for state in ("pid", "stopping", "off"))

  @staticmethod
  def sent(name, signals, cycles, v_ego=20., esp_hold=False):
    """
    Run one 10 ms control cycle per (TSK_Status, gas pressed, enabled, longActive, longControlState) with a request of -1.6 m/s^2.

    Returns the values of the signals in each message with that name that was sent.
    """
    CP = CarInterface.get_non_essential_params(CAR.SKODA_SUPERB_MK3)
    CP.openpilotLongitudinalControl = True
    CI, pt, packer = CarInterface(CP), CanBus(CP).pt, CANPacker("vw_mqb")
    CI.update([])  # CANParser ignores a message until CarState has read it once
    parser = CANParser("vw_mqb", [(name, 0)], pt)
    addr = packer.dbc.name_to_msg[name].address

    sent = []
    for i, (tsk_status, gas, enabled, long_active, state) in enumerate(cycles, start=1):
      CI.update([(i * 10000000, [packer.make_can_msg("TSK_06", pt, {"TSK_Status": tsk_status}),
                                 packer.make_can_msg("Motor_20", pt, {"MO_Fahrpedalrohwert_01": 0.4 if gas else 0}),
                                 packer.make_can_msg("ESP_21", pt, {"ESP_Haltebestaetigung": esp_hold})])])
      CI.CS.out.vEgo = v_ego
      CC = structs.CarControl(enabled=enabled, longActive=long_active)
      CC.actuators.accel = -1.6 if long_active else 0.
      CC.actuators.longControlState = state
      _, msgs = CI.CC.update(CC.as_reader(), CI.CS, 0)
      msgs = [msg for msg in msgs if msg[0] == addr and msg[2] == pt]
      if msgs:
        parser.update([(i * 10000000, msgs)])
        sent.append(tuple(round(parser.vl[name][signal], 2) for signal in signals))
    return sent

  def test_acc_stays_engaged_with_a_neutral_request_from_press_to_release(self):
    engaged, overriding = (True, True, self.PID), (True, False, self.OFF)
    cycles = [
      (3, False, *engaged), (3, False, *engaged),
      (3, True, *engaged), (3, True, *overriding),  # longActive and the drivetrain follow the pedal later
      (4, True, *overriding), (4, True, *overriding),
      (4, False, *overriding), (4, False, *overriding),
      (3, False, *overriding), (3, False, *engaged),
      (3, False, *engaged), (3, False, *engaged),
    ]
    for name in ("ACC_06", "ACC_07"):
      with self.subTest(name):
        self.assertEqual([accel for accel, in self.sent(name, ["ACC_Sollbeschleunigung_02"], cycles)], [-1.6, 0., 0., 0., 0., -1.6])
    self.assertEqual([status for status, in self.sent("ACC_06", ["ACC_Status_ACC"], cycles)], [3, 3, 4, 4, 3, 3])

  def test_acc_stays_engaged_for_a_press_shorter_than_the_message_period(self):
    cycles = [(3, False, True, True, self.PID), (3, True, True, True, self.PID), (3, False, True, False, self.OFF),
              (3, False, True, True, self.PID), (3, False, True, True, self.PID)]
    self.assertEqual(self.sent("ACC_06", ["ACC_Status_ACC", "ACC_Sollbeschleunigung_02"], cycles), [(3, -1.6), (3, 0.), (3, -1.6)])

  def test_acc_stays_engaged_when_long_active_drops_after_the_release(self):
    cycles = [(3, True, True, True, self.PID)] * 2 + [(3, False, True, True, self.PID)] * 2 + \
             [(3, False, True, False, self.OFF)] * 2 + [(3, False, True, True, self.PID)]
    self.assertEqual(self.sent("ACC_06", ["ACC_Status_ACC", "ACC_Sollbeschleunigung_02"], cycles), [(3, 0.), (3, -1.6), (3, 0.), (3, -1.6)])

  def test_status_follows_the_drivetrain(self):
    for name, tsk_status, gas, enabled, long_active, expected in (
      ("gas pressed, drivetrain in standby", 2, True, True, False, (3, 0.)),
      ("gas pressed, drivetrain regulates", 3, True, True, False, (3, 0.)),
      ("gas pressed, drivetrain overridden", 4, True, True, False, (4, 0.)),
      ("gas released, drivetrain still overridden", 4, False, True, True, (4, -1.6)),
      ("gas pressed, drivetrain faulted", 6, True, True, False, (6, 0.)),
      ("gas pressed, disengaged", 4, True, False, False, (2, 3.01)),
      ("no gas, disengaged", 2, False, False, False, (2, 3.01)),
      ("gas released, longActive not back yet", 3, False, True, False, (3, 0.)),
    ):
      with self.subTest(name):
        cycles = [(tsk_status, gas, enabled, long_active, self.PID if long_active else self.OFF)]
        self.assertEqual(self.sent("ACC_06", ["ACC_Status_ACC", "ACC_Sollbeschleunigung_02"], cycles), [expected])
        self.assertEqual(self.sent("ACC_02", ["ACC_Status_Anzeige"], cycles), [(expected[0],)])

  def test_disengaging_with_the_gas_pressed_ends_the_override(self):
    cycles = [(4, True, True, False, self.OFF)] * 2 + [(4, True, False, False, self.OFF)] * 2
    self.assertEqual(self.sent("ACC_06", ["ACC_Status_ACC"], cycles), [(4,), (2,)])

  def test_other_signals_are_those_of_an_engaged_acc(self):
    cycles = [(4, True, True, False, self.OFF)]
    acc_06 = ["ACC_StartStopp_Info", "ACC_neg_Sollbeschl_Grad_02", "ACC_pos_Sollbeschl_Grad_02", "ACC_Anfahren", "ACC_Anhalten"]
    self.assertEqual(self.sent("ACC_06", acc_06, cycles), [(1, 4., 0.6, 0, 0)])
    self.assertEqual(self.sent("ACC_07", ["ACC_Freilauf_Info", "ACC_Anforderung_HMS", "ACC_Folgebeschl"], cycles), [(2, 0, 3.02)])

  def test_standstill_hold_release(self):
    start, no_hold, hold = (4, 1, 0), (0, 0, 0), (3, 0, 0)
    for name, v_ego, esp_hold, cycle, expected in (
      ("held by the ESP, gas pressed", 0., True, (3, True, True, False, self.OFF), start),
      ("held by the ESP, gas pressed while openpilot is stopping", 0., True, (3, True, True, True, self.STOPPING), start),
      ("standing, not held, gas pressed", 0., False, (3, True, True, False, self.OFF), start),
      ("rolling, gas pressed", 0.3, False, (3, True, True, False, self.OFF), no_hold),
      ("rolling, gas pressed while openpilot is stopping", 0.3, False, (3, True, True, True, self.STOPPING), no_hold),
      ("held by the ESP, openpilot starts", 0., True, (3, False, True, True, self.PID), start),
      ("held by the ESP, openpilot is stopping", 0., True, (3, False, True, True, self.STOPPING), (3, 0, 1)),
      ("held by the ESP, gas released, longActive not back yet", 0., True, (3, False, True, False, self.OFF), hold),
      ("held by the ESP, gas released, longActive just dropped", 0., True, (3, False, True, False, self.PID), hold),
      ("held by the ESP, gas released, longActive just dropped while stopping", 0., True, (3, False, True, False, self.STOPPING), hold),
      ("standing, not held, gas pressed while disengaged", 0., False, (3, True, False, False, self.OFF), no_hold),
    ):
      with self.subTest(name):
        self.assertEqual(self.sent("ACC_07", ["ACC_Anforderung_HMS", "ACC_Anfahren", "ACC_Anhalten"], [cycle], v_ego, esp_hold), [expected])
        self.assertEqual(self.sent("ACC_06", ["ACC_Anfahren", "ACC_Anhalten"], [cycle], v_ego, esp_hold), [expected[1:]])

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

class TestVolkswagenMQBRadarMessages(unittest.TestCase):
  GRA_ACC_01, TSK_06 = 0x12B, 0x120

  @staticmethod
  def sent_to_radar(*updates, openpilot_long=True):
    """
    Run one control cycle per list of received frames and return the frames that each cycle sends to the radar bus.

    A cycle without frames runs first, because CANParser ignores a message until CarState has read it once.
    """
    CP = CarInterface.get_non_essential_params(CAR.SKODA_SUPERB_MK3)
    CP.networkLocation = structs.CarParams.NetworkLocation.gateway
    CP.openpilotLongitudinalControl = openpilot_long
    CP.pcmCruise = not openpilot_long
    CI, CAN = CarInterface(CP), CanBus(CP)
    CC = structs.CarControl().as_reader()

    sent = []
    for i, frames in enumerate([[], *updates]):
      CI.update([(i * 10000000, [CanData(addr, bytes.fromhex(dat), CAN.pt) for addr, dat in frames])])
      _, msgs = CI.CC.update(CC, CI.CS, 0)
      sent.append([(addr, dat.hex()) for addr, dat, bus in msgs if bus == CAN.cam])
    return sent

  def test_radar_sees_standby_and_no_stalk_press(self):
    # Recorded on a 2018 Superb Mk3. Expected frames are recorded ones with the same counter.
    for name, addr, received, expected in (
      ("standby", self.TSK_06, "1e0300020008ff21", "1e0300020008ff21"),
      ("engaged", self.TSK_06, "c903000300085320", "1e0300020008ff21"),
      ("engaged, braking", self.TSK_06, "4cd3005300082820", "1e0300020008ff21"),
      ("disengaging, braking", self.TSK_06, "5fb306550008ff21", "1e0300020008ff21"),
      ("stalk at rest", self.GRA_ACC_01, "b81d801200000000", "b81d801200000000"),
      ("stalk up", self.GRA_ACC_01, "7f1d821200000000", "b81d801200000000"),
      ("stalk down", self.GRA_ACC_01, "191d841200000000", "b81d801200000000"),
    ):
      with self.subTest(name):
        self.assertEqual(self.sent_to_radar([(addr, received)]), [[], [(addr, expected)]])

  def test_radar_sees_no_press_of_any_stalk_button(self):
    packer = CANPacker("vw_mqb")
    released = packer.make_can_msg("GRA_ACC_01", 0, {"COUNTER": 5, "GRA_Hauptschalter": 1})[1].hex()
    for signal, value in (("GRA_Abbrechen", 1), ("GRA_Limiter", 1), ("GRA_Tip_Setzen", 1), ("GRA_Tip_Wiederaufnahme", 1),
                          ("GRA_Verstellung_Zeitluecke", 1), ("GRA_Verstellung_Zeitluecke", 2), ("GRA_Tip_Stufe_2", 1)):
      with self.subTest(signal, value=value):
        pressed = packer.make_can_msg("GRA_ACC_01", 0, {"COUNTER": 5, "GRA_Hauptschalter": 1, signal: value})[1].hex()
        self.assertEqual(self.sent_to_radar([(self.GRA_ACC_01, pressed)]), [[], [(self.GRA_ACC_01, released)]])

  def test_radar_sees_main_switch_and_stalk_type(self):
    frame = CANPacker("vw_mqb").make_can_msg("GRA_ACC_01", 0, {"COUNTER": 5, "GRA_Hauptschalter": 1, "GRA_Typ_Hauptschalter": 1, "GRA_Codierung": 1,
                                                               "GRA_Fehler": 1, "GRA_Typ468": 2, "GRA_ButtonTypeInfo": 2})[1].hex()
    self.assertEqual(self.sent_to_radar([(self.GRA_ACC_01, frame)]), [[], [(self.GRA_ACC_01, frame)]])

  def test_radar_sees_standby_while_gas_overrides_acc(self):
    override = CANPacker("vw_mqb").make_can_msg("TSK_06", 0, {"COUNTER": 3, "TSK_Status": 4, "TSK_Hauptschalter_GRA_ACC": 2,
                                                              "TSK_ax_Getriebe_02": 0, "TSK_zul_Regelabw": 0.192})[1].hex()
    self.assertEqual(self.sent_to_radar([(self.TSK_06, override)]), [[], [(self.TSK_06, "1e0300020008ff21")]])

  def test_radar_sees_main_switch_and_faults(self):
    packer = CANPacker("vw_mqb")
    for status in (0, 1, 6, 7):
      with self.subTest(status=status):
        frame = packer.make_can_msg("TSK_06", 0, {"COUNTER": 5, "TSK_Status": status, "TSK_Radbremsmom": 80})[1].hex()
        self.assertEqual(self.sent_to_radar([(self.TSK_06, frame)]), [[], [(self.TSK_06, frame)]])

  def test_radar_gets_each_received_frame_once(self):
    packer = CANPacker("vw_mqb")
    for name, addr in (("TSK_06", self.TSK_06), ("GRA_ACC_01", self.GRA_ACC_01)):
      with self.subTest(name):
        first, second, third = [(addr, packer.make_can_msg(name, 0, {"COUNTER": counter})[1].hex()) for counter in range(3)]
        self.assertEqual(self.sent_to_radar([first], [], [second, third], []), [[], [first], [], [second, third], []])

  def test_radar_gets_both_messages_received_in_one_update(self):
    received = [(self.TSK_06, "c903000300085320"), (self.GRA_ACC_01, "7f1d821200000000")]
    self.assertCountEqual(self.sent_to_radar(received)[1], [(self.TSK_06, "1e0300020008ff21"), (self.GRA_ACC_01, "b81d801200000000")])

  def test_radar_gets_both_frames_when_acc_disengages_within_an_update(self):
    engaged, standby = (self.TSK_06, "c903000300085320"), (self.TSK_06, CANPacker("vw_mqb").make_can_msg("TSK_06", 0, {"COUNTER": 4, "TSK_Status": 2})[1].hex())
    self.assertEqual(self.sent_to_radar([engaged, standby]), [[], [(self.TSK_06, "1e0300020008ff21"), standby]])

  def test_nothing_is_sent_to_the_radar_with_stock_long(self):
    received = [(self.TSK_06, "c903000300085320"), (self.GRA_ACC_01, "7f1d821200000000")]
    self.assertEqual(self.sent_to_radar(received, openpilot_long=False), [[], []])

class TestVolkswagenMQBRadarBrakeRequest(unittest.TestCase):
  @staticmethod
  def brake_request(follow_accel, acc_status, openpilot_long=True, network_location=structs.CarParams.NetworkLocation.gateway):
    CP = CarInterface.get_non_essential_params(CAR.SKODA_SUPERB_MK3)
    CP.networkLocation = network_location
    CP.openpilotLongitudinalControl = openpilot_long
    CI, CAN, packer = CarInterface(CP), CanBus(CP), CANPacker("vw_mqb")
    CI.update([])  # CANParser ignores a message until CarState has read it once
    radar_bus = CAN.cam if network_location == structs.CarParams.NetworkLocation.gateway else CAN.pt
    frames = [packer.make_can_msg("ACC_06", radar_bus, {"ACC_Status_ACC": acc_status}),
              packer.make_can_msg("ACC_07", radar_bus, {"ACC_Folgebeschl": follow_accel})]
    return round(CI.update([(1, frames)]).stockAccBrakeRequest, 2)

  def test_request_is_the_braking_of_a_radar_in_standby(self):
    for name, follow_accel, acc_status, expected in (
      ("braking", -1.6, 2, -1.6),
      ("slight braking", -0.04, 2, -0.04),
      ("accelerating after its target", 0.5, 2, 0.),
      ("no target", 3.02, 2, 0.),
      ("main switch off", -1.6, 0, 0.),
      ("starting up", -1.6, 1, 0.),
      ("controlling", -1.6, 3, 0.),
      ("temporary fault", -1.6, 6, 0.),
      ("permanent fault", -1.6, 7, 0.),
    ):
      with self.subTest(name):
        self.assertEqual(self.brake_request(follow_accel, acc_status), expected)

  def test_no_request_with_stock_long(self):
    self.assertEqual(self.brake_request(-1.6, 2, openpilot_long=False), 0.)

  def test_no_request_with_a_camera_harness(self):
    self.assertEqual(self.brake_request(-1.6, 2, network_location=structs.CarParams.NetworkLocation.fwdCamera), 0.)

  def test_radar_bus_is_invalid_once_the_request_or_its_status_stops(self):
    for name, stopped, expected in (("both sent for 0.5 s", None, True), ("request stops after 0.02 s", "ACC_07", False),
                                    ("status stops after 0.02 s", "ACC_06", False)):
      with self.subTest(name):
        CP = CarInterface.get_non_essential_params(CAR.SKODA_SUPERB_MK3)
        CP.networkLocation = structs.CarParams.NetworkLocation.gateway
        CP.openpilotLongitudinalControl = True
        CI, CAN, packer = CarInterface(CP), CanBus(CP), CANPacker("vw_mqb")
        CI.update([])  # CANParser ignores a message until CarState has read it once
        for frame in range(50):
          names = [msg for msg in ("ACC_02", "ACC_06", "ACC_07", "ACC_10") if msg != stopped or frame < 2]
          CI.update([((frame + 1) * 10000000, [packer.make_can_msg(msg, CAN.cam, {"COUNTER": frame % 16}) for msg in names])])
        self.assertEqual(CI.can_parsers[Bus.cam].can_valid, expected)

class TestVolkswagenMQBTakeoverFromRadar(unittest.TestCase):
  def test_acc_counters_continue_from_the_radar(self):
    CP = CarInterface.get_non_essential_params(CAR.SKODA_SUPERB_MK3)
    CP.networkLocation = structs.CarParams.NetworkLocation.gateway
    CP.openpilotLongitudinalControl = True
    CI, CAN, packer = CarInterface(CP), CanBus(CP), CANPacker("vw_mqb")
    CC = structs.CarControl().as_reader()
    CI.update([])  # CANParser ignores a message until CarState has read it once

    def radar_sends(acc_02, acc_06):
      counters = {"ACC_02": acc_02, "ACC_06": acc_06}
      CI.update([(1, [packer.make_can_msg(name, CAN.cam, {"COUNTER": counter}) for name, counter in counters.items()])])

    radar_sends(3, 8)
    radar_sends(4, 9)
    sent = {"ACC_02": [], "ACC_06": [], "ACC_07": []}
    for frame in range(18):
      for addr, dat, bus in CI.CC.update(CC, CI.CS, 0)[1]:
        name = packer.dbc.addr_to_msg[addr].name
        if bus == CAN.pt and name in sent:
          sent[name].append(dat[1] & 0xF)
      radar_sends((5 + frame) % 16, (10 + frame) % 16)
    self.assertEqual(sent, {"ACC_02": [5, 6, 7], "ACC_06": [10, 11, 12, 13, 14, 15, 0, 1, 2], "ACC_07": [0, 1, 2, 3, 4, 5, 6, 7, 8]},
                     "continuing ACC_07 would make it required for a valid CAN state on every MQB car")

class TestVolkswagenPQGasOverride(unittest.TestCase):
  def test_acc_is_in_standby_while_gas_is_pressed(self):
    CP = CarInterface.get_non_essential_params(CAR.VOLKSWAGEN_PASSAT_NMS)
    CP.openpilotLongitudinalControl = True
    CI = CarInterface(CP)
    CI.update([])  # sets the stock message values the controller forwards
    CI.CS.out.cruiseState.available = True
    CI.CS.out.gasPressed = True
    _, msgs = CI.CC.update(structs.CarControl(enabled=True, longActive=False).as_reader(), CI.CS, 0)

    parser = CANParser("vw_pq", [("ACC_System", 0), ("ACC_GRA_Anzeige", 0)], CanBus(CP).pt)
    parser.update([(1, msgs)])
    acc = parser.vl["ACC_System"]
    self.assertEqual((acc["ACS_Sta_ADR"], round(acc["ACS_Sollbeschl"], 2), parser.vl["ACC_GRA_Anzeige"]["ACA_StaACC"]), (2, 3.01, 2))

class TestVolkswagenMEBGasOverride(unittest.TestCase):
  def test_status_and_request_come_from_openpilot_while_gas_is_pressed(self):
    CP = CarInterface.get_non_essential_params(CAR.VOLKSWAGEN_ID4_MK1)
    CP.openpilotLongitudinalControl = True
    CI = CarInterface(CP)
    CI.update([])  # sets the stock message values the controller forwards
    CI.CS.out.cruiseState.available = True
    CI.CS.out.gasPressed = True
    CC = structs.CarControl(enabled=True, longActive=False)
    CC.actuators.accel = 0.5
    parser = CANParser("vw_meb_generated", [("ACC_18", 0)], CanBus(CP).pt)
    for override, status in ((False, 3), (True, 4)):
      with self.subTest(override=override):
        CC.cruiseControl.override = override
        CI.CC.frame = 0
        _, msgs = CI.CC.update(CC.as_reader(), CI.CS, 0)
        parser.update([(1 + override, msgs)])
        acc = parser.vl["ACC_18"]
        self.assertEqual((acc["ACC_Status_ACC"], round(acc["ACC_Sollbeschleunigung_02"], 2)), (status, 0.5))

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

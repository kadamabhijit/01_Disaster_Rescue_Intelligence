import json
import time
import unittest
from unittest.mock import patch

from intelligence.mission_controller import MissionController
from intelligence.udp_receiver import process_datagram


class TestUDPReceiverLogic(unittest.TestCase):

    def setUp(self):
        self.last_sequences = {}
        self.address = ("127.0.0.1", 50634)

        self.packet = {
            "sequence": 1,
            "timestamp": 100.0,
            "sensors": {
                "gas_level": 450,
                "temperature": 30,
                "distance": 15,
            },
            "sensor_timestamps": {
                "gas_level": 100.0,
                "temperature": 100.0,
                "distance": 100.0,
            },
        }

    def send_packet(self, packet):
        raw_data = json.dumps(packet).encode("utf-8")
        return process_datagram(
            raw_data,
            self.address,
            self.last_sequences,
        )

    def test_valid_packet_is_processed(self):
        with patch(
            "intelligence.udp_receiver.process_json_line"
        ) as mock_process:
            mock_process.return_value = {
                "status": "PROCESSED",
                "assessment": {
                    "hazard_detected": True,
                    "hazards": ["HIGH_GAS_LEVEL"],
                    "obstacles": ["NEARBY_OBSTACLE"],
                },
            }

            result = self.send_packet(self.packet)

        self.assertEqual(result["status"], "PROCESSED")
        self.assertEqual(self.last_sequences["127.0.0.1"], 1)

    def test_malformed_json_is_rejected(self):
        result = process_datagram(
            b"{invalid-json",
            self.address,
            self.last_sequences,
        )

        self.assertEqual(result["status"], "INVALID_JSON")
        self.assertIsNone(result["assessment"])

    def test_invalid_packet_is_rejected(self):
        invalid_packet = {
            "timestamp": "not-a-number",
            "sensors": {},
            "sensor_timestamps": {},
        }

        result = self.send_packet(invalid_packet)

        self.assertEqual(result["status"], "INVALID_PACKET")
        self.assertIsNone(result["assessment"])

    def test_duplicate_sequence_is_rejected(self):
        self.last_sequences["127.0.0.1"] = 1

        result = self.send_packet(self.packet)

        self.assertEqual(
            result["status"],
            "DUPLICATE_OR_OUT_OF_ORDER_PACKET",
        )
        self.assertIsNone(result["assessment"])

    def test_out_of_order_sequence_is_rejected(self):
        self.last_sequences["127.0.0.1"] = 5
        self.packet["sequence"] = 3

        result = self.send_packet(self.packet)

        self.assertEqual(
            result["status"],
            "DUPLICATE_OR_OUT_OF_ORDER_PACKET",
        )
        self.assertIsNone(result["assessment"])

    def test_failed_processing_does_not_advance_sequence(self):
        with patch(
            "intelligence.udp_receiver.process_json_line"
        ) as mock_process:
            mock_process.return_value = {
                "status": "INVALID_PACKET",
                "assessment": None,
            }

            result = self.send_packet(self.packet)

        self.assertEqual(result["status"], "INVALID_PACKET")
        self.assertNotIn("127.0.0.1", self.last_sequences)


def retreat_packet(sequence, gas_level, position=None):
    """A valid packet whose only hazard is the gas reading."""
    timestamp = time.monotonic()
    sensors = {
        "gas_level": gas_level,
        "temperature": 30.0,
        "distance": 150.0,
    }

    packet = {
        "sequence": sequence,
        "timestamp": timestamp,
        "sensors": sensors,
        "sensor_timestamps": {name: timestamp for name in sensors},
    }

    if position is not None:
        packet["position"] = position

    return json.dumps(packet).encode("utf-8")


class TestUDPReceiverRetreat(unittest.TestCase):
    """The live receiver path: assessment, trail and return path together."""

    def setUp(self):
        self.last_sequences = {}
        self.address = ("127.0.0.1", 50635)
        self.controller = MissionController(model="v1")

    def send(self, raw_data, position=None):
        return process_datagram(
            raw_data,
            self.address,
            self.last_sequences,
            controller=self.controller,
            position=position,
        )

    def test_a_packet_position_is_recorded_in_the_trail(self):
        result = self.send(
            retreat_packet(
                1,
                100,
                {"latitude": 12.9692, "longitude": 79.1559},
            )
        )

        self.assertEqual(result["status"], "PROCESSED")
        self.assertFalse(result["retreat"]["active"])
        self.assertEqual(self.controller.planner.trail_length, 1)

    def test_severe_gas_starts_a_retreat_with_a_leg(self):
        self.send(
            retreat_packet(
                1,
                100,
                {"latitude": 12.9692, "longitude": 79.1559},
            )
        )

        result = self.send(
            retreat_packet(
                2,
                900,
                {"latitude": 12.9700, "longitude": 79.1559},
            )
        )

        retreat = result["retreat"]

        self.assertTrue(retreat["active"])
        self.assertEqual(retreat["reason"], "PRIORITY_HIGH")
        self.assertEqual(retreat["remaining_waypoints"], 1)

        leg = retreat["next_leg"]

        self.assertIsNotNone(leg)
        self.assertAlmostEqual(leg["latitude"], 12.9692, places=4)
        self.assertTrue(80.0 <= leg["distance_m"] <= 100.0)
        self.assertTrue(170.0 <= leg["bearing_deg"] <= 190.0)

    def test_the_gps_fix_is_used_when_the_packet_has_no_position(self):
        result = self.send(
            retreat_packet(1, 100),
            position=(12.9692, 79.1559),
        )

        self.assertEqual(result["status"], "PROCESSED")
        self.assertEqual(self.controller.planner.trail_length, 1)

    def test_a_bad_packet_position_falls_back_to_the_fix(self):
        result = self.send(
            retreat_packet(
                1,
                100,
                {"latitude": "north", "longitude": 79.1559},
            ),
            position=(12.9692, 79.1559),
        )

        self.assertEqual(result["status"], "PROCESSED")
        self.assertEqual(self.controller.planner.trail_length, 1)

    def test_a_retreat_without_a_position_has_nothing_to_follow(self):
        """The trigger is still reported, but there is no trail to go back to."""
        result = self.send(retreat_packet(1, 900))

        retreat = result["retreat"]

        self.assertEqual(retreat["reason"], "PRIORITY_HIGH")
        self.assertEqual(retreat["state"], "COMPLETE")
        self.assertFalse(retreat["active"])
        self.assertIsNone(retreat["next_waypoint"])
        self.assertIsNone(retreat["next_leg"])
        self.assertEqual(self.controller.planner.trail_length, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)

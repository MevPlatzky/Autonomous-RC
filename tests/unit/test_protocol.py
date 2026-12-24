"""Offline unit tests for UDP command encoding, deadzone mapping, inversion, and stop bursts."""

from __future__ import annotations

from dataclasses import replace

from autonomous_rc.config import AppConfig
from autonomous_rc.core.types import ControlCommand
from autonomous_rc.hardware.protocol import UdpCommandClient
from conftest import MockUdpTransport


def _verify_xor_checksum(packet: bytes) -> None:
    assert len(packet) == 16
    assert packet[14] == (packet[9] ^ packet[10] ^ packet[11])


def test_base_neutral_packet_and_checksum(default_config: AppConfig) -> None:
    transport = MockUdpTransport()
    client = UdpCommandClient(default_config, transport=transport, sleep_fn=lambda _: None)

    raw, payload = client.send_command(ControlCommand.stop())
    assert raw.steering == 128
    assert raw.throttle == 128
    assert payload == bytes.fromhex("ca 47 d5 00 00 00 00 00 66 80 80 80 00 00 80 99")
    _verify_xor_checksum(payload)

    sent = transport.snapshot()
    assert len(sent) == 1
    assert sent[0] == (payload, ("172.16.11.1", 23458))


def test_steering_and_throttle_deadzone_mapping_default(default_config: AppConfig) -> None:
    client = UdpCommandClient(default_config, transport=MockUdpTransport(), sleep_fn=lambda _: None)

    assert client.map_steering(0.0) == 64
    assert client.map_steering(50.0) == 128
    assert client.map_steering(100.0) == 192
    assert client.map_steering(-20.0) == 64
    assert client.map_steering(150.0) == 192

    # Stop always maps strictly to stop_byte (128)
    assert client.map_throttle(0.0) == 128
    assert client.map_throttle(-5.0) == 128
    # Non-zero speeds span [min_effective_byte=138, max_effective_byte=152] monotonically
    b_low = client.map_throttle(1.0)
    b_mid = client.map_throttle(50.0)
    b_high = client.map_throttle(100.0)
    assert b_low == 138
    assert b_mid == 145
    assert b_high == 152
    assert b_low <= b_mid <= b_high
    assert client.map_reverse_smoke_test() == 118

    pkt = client.build_packet(64, 138)
    _verify_xor_checksum(pkt)
    assert pkt[9] == 0x40
    assert pkt[10] == 0x8A


def test_polarity_inversion(default_config: AppConfig) -> None:
    inverted_cfg = replace(
        default_config,
        steering=replace(default_config.steering, invert=True),
        throttle=replace(default_config.throttle, invert=True),
    )
    client = UdpCommandClient(inverted_cfg, transport=MockUdpTransport(), sleep_fn=lambda _: None)

    assert client.map_steering(0.0) == 192
    assert client.map_steering(50.0) == 128
    assert client.map_steering(100.0) == 64

    assert client.map_throttle(0.0) == 128
    assert client.map_throttle(50.0) == 111
    assert client.map_throttle(100.0) == 104
    assert client.map_reverse_smoke_test() == 138


def test_asymmetric_steering_mapping(default_config: AppConfig) -> None:
    asym_cfg = replace(
        default_config,
        steering=replace(
            default_config.steering,
            left_max_offset=64,
            right_max_offset=40,
            invert=False,
        ),
    )
    client = UdpCommandClient(asym_cfg, transport=MockUdpTransport(), sleep_fn=lambda _: None)

    assert client.map_steering(0.0) == 64
    assert client.map_steering(25.0) == 96
    assert client.map_steering(50.0) == 128
    assert client.map_steering(75.0) == 148
    assert client.map_steering(100.0) == 168

    pkt = client.build_packet(client.map_steering(100.0), client.map_throttle(0.0))
    _verify_xor_checksum(pkt)

    inv_asym_cfg = replace(
        asym_cfg,
        steering=replace(asym_cfg.steering, invert=True),
    )
    inv_client = UdpCommandClient(inv_asym_cfg, transport=MockUdpTransport(), sleep_fn=lambda _: None)

    assert inv_client.map_steering(0.0) == 192
    assert inv_client.map_steering(50.0) == 128
    assert inv_client.map_steering(100.0) == 88


def test_send_stop_burst_dispatches_ten_neutral_packets(default_config: AppConfig) -> None:
    sleeps: list[float] = []
    transport = MockUdpTransport()
    client = UdpCommandClient(default_config, transport=transport, sleep_fn=sleeps.append)

    packets = client.send_stop_burst()
    assert len(packets) == 10
    assert len(sleeps) == 9
    assert all(s == default_config.safety.stop_burst_interval_s for s in sleeps)
    for pkt in packets:
        assert pkt[9] == 128
        assert pkt[10] == 128
        _verify_xor_checksum(pkt)

    client.close()
    assert transport.closed is True
    client.send_raw(192, 138)
    assert len(transport.snapshot()) == 10

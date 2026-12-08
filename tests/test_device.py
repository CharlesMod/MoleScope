"""Verify Vulkan 1.4 and RT-Core hardware initialization on the host GPU."""

import molescope


def test_vulkan_rt_device_probe():
    info = molescope.device_info()
    assert info["has_ray_query"] is True
    assert info["has_accel_struct"] is True
    assert info["vram_mb"] > 0
    assert info["timestamp_period_ns"] > 0.0

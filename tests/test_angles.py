import math
import pytest
from src.pose.angles import angle_3points, angle_to_vertical, horizontal_distance, angular_velocity


def test_right_angle():
    a = (0, 0)
    b = (1, 0)
    c = (1, 1)
    assert abs(angle_3points(a, b, c) - 90.0) < 0.01


def test_straight_line():
    a = (0, 0)
    b = (1, 0)
    c = (2, 0)
    assert abs(angle_3points(a, b, c) - 180.0) < 0.01


def test_45_degree():
    a = (0, 1)
    b = (0, 0)
    c = (1, 1)
    result = angle_3points(a, b, c)
    assert abs(result - 45.0) < 0.5


def test_vertical_upright():
    a = (0, 0)
    b = (0, 1)
    result = angle_to_vertical(a, b)
    assert abs(result - 0.0) < 0.01


def test_vertical_horizontal():
    a = (0, 0)
    b = (1, 0)
    result = angle_to_vertical(a, b)
    assert abs(result - 90.0) < 0.01


def test_horizontal_distance():
    a = (10, 50)
    b = (60, 100)
    assert horizontal_distance(a, b) == pytest.approx(50.0)


def test_angular_velocity_constant():
    angles = [0.0, 10.0, 20.0, 30.0]
    vel = angular_velocity(angles, fps=1.0)
    assert len(vel) == len(angles)
    assert all(abs(v - 10.0) < 0.01 for v in vel[1:])


def test_angle_3points_with_z():
    a = (0, 0, 5)
    b = (1, 0, 3)
    c = (1, 1, 2)
    result = angle_3points(a, b, c)
    assert abs(result - 90.0) < 0.01

#!/usr/bin/env python3
"""Create a four-driven-wheel Gazebo youBot while preserving upstream body/arm.

This is a *simulation adapter*; does not modify the a2s or Askenavn sources.
It deliberately keeps the four-wheel motor interface used by the Askenavn
MecanumDriveController, but maps physical drive motors to wheel_joint_*.

There are three contact models: static and dynamic friction surrogates, and
individually hinged passive roller cylinders (experimental Gazebo ODE).
"""
import argparse
import math
import subprocess
import sys
import xml.etree.ElementTree as ET


WHEELS = ("fl", "fr", "bl", "br")
LEFT_WHEELS = {"fl", "bl"}
# X-configuration. Approximate preferred roller directions in each wheel frame.
ROLLER_DIRECTIONS = {
    "fl": "1 -1 0",
    "fr": "1 1 0",
    "bl": "1 1 0",
    "br": "1 -1 0",
}



# The roller mesh geometry is constructed in SI units rather than copied from
# other repositories. 12 passive rollers per wheel, each with its own joint.
ROLLER_COUNT = 12
ROLLER_RADIUS = 0.0095
WHEEL_RADIUS = 0.0475
ROLLER_CENTER_RADIUS = WHEEL_RADIUS - ROLLER_RADIUS
ROLLER_LENGTH = 0.026
ROLLER_MASS = 0.012
ROLLER_HANDEDNESS = {"fl": -1, "fr": 1, "bl": 1, "br": -1}


def _fmt(value):
    return "%.9g" % value


def add_passive_rollers(root, corner, wheel, collision_geometry):
    """Build passive 45-degree mecanum rollers around one driven wheel.

    Their axes remain tangent to the rotating wheel while each roller can spin
    about its own axis; motor actuation stays on wheel_joint_<corner>.
    """
    for element in list(collision_geometry):
        collision_geometry.remove(element)
    # Smaller core: do NOT let the hub touch the ground instead of rollers.
    ET.SubElement(collision_geometry, "cylinder",
                  {"radius": "0.026", "length": "0.026"})
    collision = require(wheel, "./collision")
    origin = collision.find("origin")
    if origin is None:
        origin = ET.SubElement(collision, "origin")
    origin.set("xyz", "0 0 0")
    origin.set("rpy", _fmt(math.pi / 2) + " 0 0")

    # Show hub and individually visible physical rollers, not a solid sphere.
    visual = wheel.find("./visual")
    if visual is not None:
        shape = visual.find("./geometry")
        if shape is not None:
            for child in list(shape):
                shape.remove(child)
            ET.SubElement(shape, "cylinder",
                          {"radius": "0.026", "length": "0.026"})
            vorigin = visual.find("./origin")
            if vorigin is None:
                vorigin = ET.SubElement(visual, "origin")
            vorigin.set("xyz", "0 0 0")
            vorigin.set("rpy", _fmt(math.pi / 2) + " 0 0")

    # Each small cylinder's longitudinal axis lies at 45° to the rolling
    # tangent and to the wheel axle. The sign alternates in an X pattern.
    sign = ROLLER_HANDEDNESS[corner]
    for n in range(ROLLER_COUNT):
        angle = 2.0 * math.pi * n / ROLLER_COUNT
        cx = ROLLER_CENTER_RADIUS * math.sin(angle)
        cz = -ROLLER_CENTER_RADIUS * math.cos(angle)
        axle = (
            math.cos(angle) / math.sqrt(2),
            sign / math.sqrt(2),
            math.sin(angle) / math.sqrt(2),
        )
        # Align the cylinder's local Z axis with the passive joint axis.
        pitch = math.acos(max(-1, min(1, axle[2])))
        yaw = math.atan2(axle[1], axle[0])
        name = "wheel_%s_roller_%02d" % (corner, n)
        link = ET.SubElement(root, "link", {"name": name})
        inertial = ET.SubElement(link, "inertial")
        ET.SubElement(inertial, "mass", {"value": _fmt(ROLLER_MASS)})
        ET.SubElement(inertial, "inertia", {
            "ixx": "1.2e-6", "ixy": "0", "ixz": "0",
            "iyy": "1.2e-6", "iyz": "0", "izz": "0.6e-6",
        })
        for kind in ("visual", "collision"):
            element = ET.SubElement(link, kind)
            ET.SubElement(element, "origin", {
                "xyz": "0 0 0",
                "rpy": "0 %s %s" % (_fmt(pitch), _fmt(yaw)),
            })
            ET.SubElement(ET.SubElement(element, "geometry"), "cylinder", {
                "radius": _fmt(ROLLER_RADIUS),
                "length": _fmt(ROLLER_LENGTH),
            })
        joint = ET.SubElement(root, "joint", {
            "name": name + "_joint", "type": "continuous",
        })
        ET.SubElement(joint, "parent", {
            "link": "wheel_link_" + corner
        })
        ET.SubElement(joint, "child", {"link": name})
        ET.SubElement(joint, "origin", {
            "xyz": " ".join(_fmt(v) for v in (cx, 0, cz)),
            "rpy": "0 0 0",
        })
        ET.SubElement(joint, "axis", {
            "xyz": " ".join(_fmt(v) for v in axle)
        })
        ET.SubElement(joint, "limit", {
            "effort": "0", "velocity": "100",
        })
        ET.SubElement(joint, "dynamics", {"damping": "0.00001", "friction": "0"})
        gazebo = ET.SubElement(root, "gazebo", {"reference": name})
        ET.SubElement(gazebo, "mu1").text = "1.0"
        ET.SubElement(gazebo, "mu2").text = "1.0"
        ET.SubElement(gazebo, "kp").text = "100000"
        ET.SubElement(gazebo, "kd").text = "10"
        ET.SubElement(gazebo, "maxVel").text = "0.1"
        ET.SubElement(gazebo, "minDepth").text = "0.001"


def require(root, query):
    item = root.find(query)
    if item is None:
        raise ValueError("Unexpected upstream youBot URDF: missing " + query)
    return item


def adapt_mecanum_model(urdf, friction_mode="static"):
    """Return a wheel-driven youBot URDF; never use for a physical robot."""
    if friction_mode not in ("static", "dynamic", "rollers"):
        raise ValueError("friction_mode must be static, dynamic or rollers")
    root = ET.fromstring(urdf)
    if root.tag != "robot":
        raise ValueError("Expected URDF <robot> root")

    caster_names = {"caster_joint_" + corner for corner in WHEELS}
    for corner in WHEELS:
        # Unlike steered wheels, real youBot Mecanum wheel modules do not yaw.
        steer = require(root, "./joint[@name='caster_joint_%s']" % corner)
        steer.set("type", "fixed")
        for child in list(steer):
            if child.tag in ("axis", "limit", "dynamics", "safety_controller"):
                steer.remove(child)

        drive = require(root, "./joint[@name='wheel_joint_%s']" % corner)
        if drive.get("type") != "continuous":
            raise ValueError("Expected continuous wheel drive joint: " + corner)
        axis = require(drive, "./axis")
        # Askenavn's controller sends NEGATIVE commands to left joints and
        # positive commands to right joints. Reverse left joint axes to match.
        axis.set("xyz", "0 -1 0" if corner in LEFT_WHEELS else "0 1 0")

        wheel = require(root, "./link[@name='wheel_link_%s']" % corner)
        geometry = require(wheel, "./collision/geometry")
        if friction_mode == "rollers":
            add_passive_rollers(root, corner, wheel, geometry)
        else:
            # Legacy one-contact surrogate retained for controlled A/B tests.
            for element in list(geometry):
                geometry.remove(element)
            ET.SubElement(geometry, "sphere", {"radius": "0.0475"})
            tag = ET.SubElement(root, "gazebo", {"reference": "wheel_link_" + corner})
            ET.SubElement(tag, "mu1").text = "1.0"
            ET.SubElement(tag, "mu2").text = "0.05"
            ET.SubElement(tag, "fdir1").text = ROLLER_DIRECTIONS[corner]

    if friction_mode == "dynamic":
        # Gazebo ODE plugin updates fdir1 against the chassis orientation.
        gazebo = ET.SubElement(root, "gazebo")
        plugin = ET.SubElement(gazebo, "plugin", {
            "name": "uirs_mecanum_friction",
            "filename": "libuirs_mecanum_friction_plugin.so",
        })
        ET.SubElement(plugin, "baseLink").text = "base_link"
        ET.SubElement(plugin, "muPrimary").text = "1.0"
        ET.SubElement(plugin, "muSecondary").text = "0.05"

    # Avoid attempting to initialize velocity motors for now-fixed caster axes.
    for trans in list(root.findall("transmission")):
        driven = trans.find("joint")
        if driven is not None and driven.get("name") in caster_names:
            root.remove(trans)
    for corner in WHEELS:
        if not any(
            (t.find("joint") is not None and
             t.find("joint").get("name") == "wheel_joint_" + corner)
            for t in root.findall("transmission")
        ):
            raise ValueError("Missing wheel drive transmission: " + corner)

    return ET.tostring(root, encoding="unicode")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="our xacro, including upstream youBot and camera")
    for field in ("x", "y", "z", "roll", "pitch", "yaw", "depth"):
        parser.add_argument("--camera-" + field, default=None)
    parser.add_argument("--friction-mode", choices=("static", "dynamic", "rollers"),
                        default="dynamic", help="rollers adds physical passive roller joints (experimental)")
    options = parser.parse_args(argv)

    args = ["xacro", options.source]
    for field in ("x", "y", "z", "roll", "pitch", "yaw", "depth"):
        value = getattr(options, "camera_" + field)
        if value is not None:
            args.append("camera_" + field + ":=" + str(value))
    try:
        expanded = subprocess.run(args, check=True, text=True,
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        sys.stdout.write(adapt_mecanum_model(expanded.stdout, options.friction_mode))
    except (OSError, subprocess.CalledProcessError, ValueError, ET.ParseError) as exc:
        print("Unable to build UIRS Mecanum robot description: " + str(exc),
              file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
